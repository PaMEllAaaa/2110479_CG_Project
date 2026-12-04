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
// Walls: the simulation keeps particles out of its outermost grid cells, so
// the container interior is [w, 1 - w]^3 with w the simulation grid spacing.
// Pick a sample resolution that puts w on a sample face (80 for a 40^3 grid).
//
// Known bias (tests/fluid_volume_test.cpp, 80^3 samples, R = 0.04): at rest
// density the error is -1.5% for the dam block and -0.6% for a floor layer.
// The iso level is half the *rest* density, so when the fluid is compressed
// it sits outside the real surface, by more the thinner the layer is
// relative to R: losses up to 20% read within 3 percentage points, but a
// true 50% loss reads ~43% and a true 80% loss (layer 0.03 thick) ~67%.
//
// The column bound (Result::columnVolume) covers that regime for a settled
// fluid: it never under-estimates the volume of a resting layer, so the loss
// it implies is a lower bound on the true loss (true 80% reads ~76%).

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
    // Settled-layer upper bound: free space in each sample column from the
    // floor up to the highest particle centre in the 3x3 neighbouring
    // columns, plus half the rest particle spacing.
    // Valid only once the fluid has settled (spray inflates it).
    double columnVolume = 0.0;
    uint32_t fluidSamples = 0;
  };

  // isSolid(x, y, z) returns true for points inside an obstacle. The fluid
  // can reach [wall, 1 - wall]^3: the simulation treats its outermost grid
  // cells as solid, so pass the simulation grid spacing as wallThickness.
  template <class IsSolid>
  FluidVolumeEstimator(uint32_t resolution, double kernelRadius,
                       double restNumberDensity, IsSolid isSolid,
                       double wallThickness, double isoLevel = 0.5)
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
    halfRestSpacing_ = 0.5 * std::cbrt(1.0 / restNumberDensity_);
    const size_t sampleCount =
        static_cast<size_t>(resolution_) * resolution_ * resolution_;
    free_.assign(sampleCount, 0U);
    density_.assign(sampleCount, 0.0F);
    restDensity_.assign(sampleCount, 0.0);
    for (uint32_t z = 0; z < resolution_; ++z) {
      for (uint32_t y = 0; y < resolution_; ++y) {
        for (uint32_t x = 0; x < resolution_; ++x) {
          const auto inside = [&](double v) {
            return v > wallThickness && v < 1.0 - wallThickness;
          };
          free_[index(x, y, z)] =
              inside(center(x)) && inside(center(y)) && inside(center(z)) &&
                      !isSolid(static_cast<float>(center(x)),
                               static_cast<float>(center(y)),
                               static_cast<float>(center(z)))
                  ? 1U
                  : 0U;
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
    columnTop_.assign(static_cast<size_t>(resolution_) * resolution_,
                      -1.0);
    for (size_t particle = 0; particle < particleCount; ++particle) {
      const auto p = position(particle);
      const auto column = [&](double v) {
        return static_cast<size_t>(std::clamp(
            static_cast<int>(v / spacing_), 0,
            static_cast<int>(resolution_) - 1));
      };
      double &top = columnTop_[column(static_cast<double>(p[0])) +
                               resolution_ * column(static_cast<double>(p[2]))];
      top = std::max(top, static_cast<double>(p[1]));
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
    for (uint32_t z = 0; z < resolution_; ++z) {
      for (uint32_t x = 0; x < resolution_; ++x) {
        // Highest particle in this column and its 8 neighbours: one column
        // holds too few particles for its top one to reach the surface.
        double top = -1.0;
        for (int dz = -1; dz <= 1; ++dz) {
          for (int dx = -1; dx <= 1; ++dx) {
            const int nx = static_cast<int>(x) + dx;
            const int nz = static_cast<int>(z) + dz;
            if (nx < 0 || nz < 0 || nx >= static_cast<int>(resolution_) ||
                nz >= static_cast<int>(resolution_)) {
              continue;
            }
            top = std::max(top, columnTop_[static_cast<size_t>(nx) +
                                           resolution_ *
                                               static_cast<size_t>(nz)]);
          }
        }
        if (top < 0.0) continue;
        const double surface = top + halfRestSpacing_;
        for (uint32_t y = 0; y < resolution_; ++y) {
          if (!free_[index(x, y, z)]) continue;
          const double bottom = center(y) - 0.5 * spacing_;
          const double covered =
              std::clamp((surface - bottom) / spacing_, 0.0, 1.0);
          if (covered <= 0.0) break;
          result.columnVolume += covered * sampleVolume;
        }
      }
    }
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
  double halfRestSpacing_ = 0.0;
  std::vector<double> columnTop_;
  std::vector<uint8_t> free_;
  std::vector<float> density_;
  std::vector<double> restDensity_;
};
