#pragma once

// Particle-density fluid volume for the closed dam-break container.
//
// FLIP particles carry mass, not volume, so their count never changes and
// cannot show volume loss. What changes is how densely they pack: when
// particles bunch up, the region they fill shrinks. This estimator measures
// that region directly:
//
//   1. Splat every particle onto a fine sample grid with a poly6 kernel of
//      radius R (a few particle spacings), giving a number density n(x).
//   2. Divide by the density a resting fluid would give at the same sample,
//      n0 * K(x), where n0 = N / V_initial is the rest number density and
//      K(x) is the kernel integrated over the part of its support that lies
//      inside the container and outside the obstacles. Without K the
//      density would drop by half at the floor and walls, and the water
//      touching them would be undercounted.
//   3. The fluid is every free sample with phi = n / (n0 K) >= 0.5, the same
//      half-density iso-surface a renderer extracts. For a flat surface and a
//      symmetric kernel the half-density level sits on the true surface, so
//      a uniformly filled block measures its own volume.
//
// The result is V = (number of fluid samples) * h^3. A fluid that packs to
// twice its rest density occupies half the samples, so V halves; isolated
// spray particles never reach phi = 0.5 and do not count, as in a rendered
// surface.
//
// Known bias (tests/fluid_volume_test.cpp): at rest density the error is
// about -1.5% for the dam block and -1% for a floor layer. When the fluid is
// compressed into a layer only ~2 kernel radii thick, smoothing pushes the
// half-density level outward, so large losses are under-reported (true 35%
// reads ~30%, true 50% reads ~46%). Losses up to ~20% read within ~1.5
// percentage points.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

class FluidVolumeEstimator {
public:
  struct Result {
    double volume = 0.0;             // samples with phi >= iso, times h^3
    double fractionalVolume = 0.0;   // sum of min(phi, 1) * h^3
    double meanFluidDensityRatio = 0.0;  // mean phi over fluid samples
    uint32_t fluidSamples = 0;
  };

  // isSolid(x, y, z) returns true for points inside an obstacle; the domain
  // is the unit cube [0, 1]^3.
  template <class IsSolid>
  FluidVolumeEstimator(uint32_t resolution, double kernelRadius,
                       double restNumberDensity, IsSolid isSolid,
                       double isoLevel = 0.5)
      : resolution_(resolution),
        spacing_(1.0 / static_cast<double>(resolution)),
        radius_(kernelRadius),
        radiusSquared_(kernelRadius * kernelRadius),
        restNumberDensity_(restNumberDensity),
        isoLevel_(isoLevel) {
    if (resolution_ < 4U || radius_ <= 0.0 || restNumberDensity_ <= 0.0) {
      throw std::invalid_argument("Invalid fluid volume estimator setup.");
    }
    reach_ = static_cast<int>(std::ceil(radius_ / spacing_));
    const size_t sampleCount =
        static_cast<size_t>(resolution_) * resolution_ * resolution_;
    free_.assign(sampleCount, 0U);
    density_.assign(sampleCount, 0.0F);
    restDensity_.assign(sampleCount, 0.0);
    for (uint32_t z = 0; z < resolution_; ++z) {
      for (uint32_t y = 0; y < resolution_; ++y) {
        for (uint32_t x = 0; x < resolution_; ++x) {
          free_[index(x, y, z)] =
              isSolid(static_cast<float>(center(x)),
                      static_cast<float>(center(y)),
                      static_cast<float>(center(z)))
                  ? 0U
                  : 1U;
        }
      }
    }
    // K(x): the discrete integral of the kernel over free samples.
    const double sampleVolume = spacing_ * spacing_ * spacing_;
    for (uint32_t z = 0; z < resolution_; ++z) {
      for (uint32_t y = 0; y < resolution_; ++y) {
        for (uint32_t x = 0; x < resolution_; ++x) {
          const size_t target = index(x, y, z);
          if (!free_[target]) continue;
          double sum = 0.0;
          forEachSampleNear(center(x), center(y), center(z),
                            [&](size_t source, double weight) {
                              if (free_[source]) sum += weight;
                            });
          restDensity_[target] = restNumberDensity_ * sum * sampleVolume;
        }
      }
    }
  }

  // position(i) returns particle i's position as something indexable [0..2].
  template <class Position>
  Result measure(size_t particleCount, Position position) {
    std::fill(density_.begin(), density_.end(), 0.0F);
    for (size_t particle = 0; particle < particleCount; ++particle) {
      const auto p = position(particle);
      forEachSampleNear(static_cast<double>(p[0]), static_cast<double>(p[1]),
                        static_cast<double>(p[2]),
                        [&](size_t sample, double weight) {
                          density_[sample] += static_cast<float>(weight);
                        });
    }
    Result result;
    const double sampleVolume = spacing_ * spacing_ * spacing_;
    double fluidDensitySum = 0.0;
    for (size_t sample = 0; sample < density_.size(); ++sample) {
      if (!free_[sample] || restDensity_[sample] <= 0.0) continue;
      const double phi =
          static_cast<double>(density_[sample]) / restDensity_[sample];
      result.fractionalVolume += std::min(phi, 1.0) * sampleVolume;
      if (phi >= isoLevel_) {
        ++result.fluidSamples;
        fluidDensitySum += phi;
      }
    }
    result.volume = static_cast<double>(result.fluidSamples) * sampleVolume;
    if (result.fluidSamples > 0U) {
      result.meanFluidDensityRatio =
          fluidDensitySum / static_cast<double>(result.fluidSamples);
    }
    return result;
  }

  uint32_t resolution() const { return resolution_; }
  double kernelRadius() const { return radius_; }
  double isoLevel() const { return isoLevel_; }

private:
  size_t index(uint32_t x, uint32_t y, uint32_t z) const {
    return static_cast<size_t>(x) +
           static_cast<size_t>(resolution_) *
               (static_cast<size_t>(y) +
                static_cast<size_t>(resolution_) * static_cast<size_t>(z));
  }
  double center(uint32_t i) const {
    return (static_cast<double>(i) + 0.5) * spacing_;
  }

  // Calls visit(sample, poly6 weight) for every sample within the kernel
  // radius of (px, py, pz). The weight is unnormalized; it cancels in phi.
  template <class Visit>
  void forEachSampleNear(double px, double py, double pz, Visit visit) const {
    const int last = static_cast<int>(resolution_) - 1;
    const auto cellOf = [&](double v) {
      return static_cast<int>(std::floor(v / spacing_));
    };
    const int cx = cellOf(px);
    const int cy = cellOf(py);
    const int cz = cellOf(pz);
    const int x0 = std::max(cx - reach_, 0);
    const int x1 = std::min(cx + reach_, last);
    const int y0 = std::max(cy - reach_, 0);
    const int y1 = std::min(cy + reach_, last);
    const int z0 = std::max(cz - reach_, 0);
    const int z1 = std::min(cz + reach_, last);
    for (int z = z0; z <= z1; ++z) {
      const double dz = center(static_cast<uint32_t>(z)) - pz;
      for (int y = y0; y <= y1; ++y) {
        const double dy = center(static_cast<uint32_t>(y)) - py;
        const double dyz = dy * dy + dz * dz;
        if (dyz >= radiusSquared_) continue;
        for (int x = x0; x <= x1; ++x) {
          const double dx = center(static_cast<uint32_t>(x)) - px;
          const double distanceSquared = dx * dx + dyz;
          if (distanceSquared >= radiusSquared_) continue;
          const double q = 1.0 - distanceSquared / radiusSquared_;
          visit(index(static_cast<uint32_t>(x), static_cast<uint32_t>(y),
                      static_cast<uint32_t>(z)),
                q * q * q);
        }
      }
    }
  }

  uint32_t resolution_;
  double spacing_;
  double radius_;
  double radiusSquared_;
  double restNumberDensity_;
  double isoLevel_;
  int reach_ = 0;
  std::vector<uint8_t> free_;
  std::vector<float> density_;
  std::vector<double> restDensity_;
};
