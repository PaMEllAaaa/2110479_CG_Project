#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr float kGravity = -9.8F;
constexpr double kDamBlockVolume = 0.30 * 0.56 * 0.76;
constexpr float kCubeMinX = 0.72F;
constexpr float kCubeMaxX = 0.88F;
constexpr float kCubeMinY = 0.0F;
constexpr float kCubeMaxY = 0.16F;
constexpr float kCubeMinZ = 0.12F;
constexpr float kCubeMaxZ = 0.28F;
constexpr std::array<float, 2> kConeCenter{0.20F, 0.80F};
constexpr float kConeRadius = 0.12F;
constexpr float kConeHeight = 0.32F;

struct Vec3 {
  float x = 0.0F;
  float y = 0.0F;
  float z = 0.0F;
};

struct Particle {
  Vec3 position;
  Vec3 velocity;
  float residual = 0.0F;
  float jitterStrength = 1.0F;
};

struct Grid {
  uint32_t n;
  float h;
  std::size_t cells;
  std::vector<std::array<float, 3>> velocity;
  std::vector<std::array<float, 3>> preForce;
  std::vector<std::array<float, 3>> weight;
  std::vector<uint32_t> count;
  std::vector<uint8_t> type;
  std::vector<float> divergence;
  std::vector<float> pressure;
  std::vector<float> pressureNext;
  std::vector<float> phase;

  explicit Grid(uint32_t resolution)
      : n(resolution),
        h(1.0F / resolution),
        cells(static_cast<std::size_t>(n) * n * n),
        velocity(cells),
        preForce(cells),
        weight(cells),
        count(cells),
        type(cells),
        divergence(cells),
        pressure(cells),
        pressureNext(cells),
        phase(cells) {}

  std::size_t index(int x, int y, int z) const {
    return static_cast<std::size_t>(x) +
           static_cast<std::size_t>(y) * n +
           static_cast<std::size_t>(z) * n * n;
  }

  bool inBounds(int x, int y, int z) const {
    return x >= 0 && y >= 0 && z >= 0 &&
           x < static_cast<int>(n) &&
           y < static_cast<int>(n) &&
           z < static_cast<int>(n);
  }

  bool obstacle(int x, int y, int z) const {
    const Vec3 center{
        (static_cast<float>(x) + 0.5F) * h,
        (static_cast<float>(y) + 0.5F) * h,
        (static_cast<float>(z) + 0.5F) * h};
    const bool cube =
        center.x >= kCubeMinX && center.x < kCubeMaxX &&
        center.y >= kCubeMinY && center.y < kCubeMaxY &&
        center.z >= kCubeMinZ && center.z < kCubeMaxZ;
    const float localHeight = center.y;
    if (localHeight >= 0.0F && localHeight <= kConeHeight) {
      const float coneRadius =
          kConeRadius * (1.0F - localHeight / kConeHeight);
      const float dx = center.x - kConeCenter[0];
      const float dz = center.z - kConeCenter[1];
      if (dx * dx + dz * dz < coneRadius * coneRadius) return true;
    }
    return cube;
  }

  bool solid(int x, int y, int z) const {
    if (!inBounds(x, y, z)) return true;
    if (x == 0 || y == 0 || z == 0 ||
        x + 1 == static_cast<int>(n) ||
        y + 1 == static_cast<int>(n) ||
        z + 1 == static_cast<int>(n)) {
      return true;
    }
    return obstacle(x, y, z);
  }
};

class ParallelExecutor {
 public:
  ParallelExecutor() {
    const unsigned hardwareThreads =
        std::max(1U, std::thread::hardware_concurrency());
    workers_.reserve(hardwareThreads);
    for (unsigned index = 0; index < hardwareThreads; ++index) {
      workers_.emplace_back([this]() { workerLoop(); });
    }
  }

  ~ParallelExecutor() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
      ++generation_;
    }
    workAvailable_.notify_all();
    for (std::thread &worker : workers_) worker.join();
  }

  ParallelExecutor(const ParallelExecutor &) = delete;
  ParallelExecutor &operator=(const ParallelExecutor &) = delete;

  unsigned workerCount() const {
    return static_cast<unsigned>(workers_.size());
  }

  void run(std::size_t begin, std::size_t end,
           std::function<void(std::size_t)> function) {
    if (begin >= end) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      function_ = std::move(function);
      next_.store(begin, std::memory_order_relaxed);
      end_ = end;
      remainingWorkers_ = workers_.size();
      exception_ = nullptr;
      cancelled_.store(false, std::memory_order_relaxed);
      ++generation_;
    }
    workAvailable_.notify_all();

    std::unique_lock<std::mutex> lock(mutex_);
    workComplete_.wait(lock, [this]() { return remainingWorkers_ == 0; });
    if (exception_) std::rethrow_exception(exception_);
  }

 private:
  void workerLoop() {
    uint64_t observedGeneration = 0;
    for (;;) {
      std::unique_lock<std::mutex> lock(mutex_);
      workAvailable_.wait(lock, [this, observedGeneration]() {
        return stopping_ || generation_ != observedGeneration;
      });
      if (stopping_) return;
      observedGeneration = generation_;
      lock.unlock();

      while (!cancelled_.load(std::memory_order_relaxed)) {
        const std::size_t index =
            next_.fetch_add(1, std::memory_order_relaxed);
        if (index >= end_) break;
        try {
          function_(index);
        } catch (...) {
          cancelled_.store(true, std::memory_order_relaxed);
          std::lock_guard<std::mutex> exceptionLock(mutex_);
          if (!exception_) exception_ = std::current_exception();
        }
      }

      lock.lock();
      if (--remainingWorkers_ == 0) workComplete_.notify_one();
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable workAvailable_;
  std::condition_variable workComplete_;
  std::function<void(std::size_t)> function_;
  std::atomic<std::size_t> next_{0};
  std::atomic<bool> cancelled_{false};
  std::size_t end_ = 0;
  std::size_t remainingWorkers_ = 0;
  uint64_t generation_ = 0;
  bool stopping_ = false;
  std::exception_ptr exception_;
};

ParallelExecutor &executor() {
  static ParallelExecutor instance;
  return instance;
}

template <typename Function>
void parallelFor(std::size_t begin, std::size_t end, Function &&function) {
  executor().run(begin, end, std::forward<Function>(function));
}

bool insideCube(const Vec3 &position) {
  return position.x >= kCubeMinX && position.x < kCubeMaxX &&
         position.y >= kCubeMinY && position.y < kCubeMaxY &&
         position.z >= kCubeMinZ && position.z < kCubeMaxZ;
}

bool insideCone(const Vec3 &position) {
  const float height = position.y;
  if (height < 0.0F || height > kConeHeight) return false;
  const float radius =
      kConeRadius * (1.0F - height / kConeHeight);
  const float dx = position.x - kConeCenter[0];
  const float dz = position.z - kConeCenter[1];
  return dx * dx + dz * dz < radius * radius;
}

bool insideObstacle(const Vec3 &position) {
  return insideCube(position) || insideCone(position);
}

std::size_t flatten(int x, int y, int z, uint32_t n) {
  return static_cast<std::size_t>(x) +
         static_cast<std::size_t>(y) * n +
         static_cast<std::size_t>(z) * n * n;
}

void clearGrid(Grid &grid) {
  parallelFor(0, grid.cells, [&grid](std::size_t id) {
    grid.velocity[id] = {0.0F, 0.0F, 0.0F};
    grid.preForce[id] = {0.0F, 0.0F, 0.0F};
    grid.weight[id] = {0.0F, 0.0F, 0.0F};
    grid.count[id] = 0;
    grid.divergence[id] = 0.0F;
    grid.pressure[id] = 0.0F;
    grid.pressureNext[id] = 0.0F;
    grid.phase[id] = 0.0F;
  });
  for (uint32_t z = 0; z < grid.n; ++z)
    for (uint32_t y = 0; y < grid.n; ++y)
      for (uint32_t x = 0; x < grid.n; ++x) {
        const auto id = grid.index(static_cast<int>(x),
                                   static_cast<int>(y),
                                   static_cast<int>(z));
        grid.type[id] =
            grid.solid(static_cast<int>(x), static_cast<int>(y),
                       static_cast<int>(z))
                ? 2
                : 0;
      }
}

struct TransferBuffers {
  std::vector<std::array<float, 3>> velocity;
  std::vector<std::array<float, 3>> weight;

  explicit TransferBuffers(std::size_t cells)
      : velocity(cells), weight(cells) {}
};

float temporalKernel(float tau) {
  if (tau < -0.5F || tau > 0.5F) return 0.0F;
  const float r = tau - 0.5F;
  const float poly6 = static_cast<float>(std::pow(
      static_cast<double>(std::max(0.0F, 1.0F - r * r)), 3));
  return (35.0F / 16.0F) * poly6;
}

void p2g(Grid &grid, std::vector<Particle> &particles,
         bool stFlip, float previousDt) {
  const std::size_t shardCount = executor().workerCount();
  const std::size_t particlesPerShard =
      (particles.size() + shardCount - 1) / shardCount;
  std::vector<TransferBuffers> local;
  local.reserve(shardCount);
  for (std::size_t shard = 0; shard < shardCount; ++shard) {
    local.emplace_back(grid.cells);
  }

  parallelFor(0, shardCount, [&](std::size_t shard) {
    const std::size_t begin = shard * particlesPerShard;
    const std::size_t end = std::min(particles.size(),
                                     begin + particlesPerShard);
    TransferBuffers &buffers = local[shard];
    for (std::size_t pi = begin; pi < end; ++pi) {
      const Particle &particle = particles[pi];
      const float temporalWeight =
          stFlip && previousDt > 0.0F
              ? temporalKernel(-particle.residual / previousDt)
              : 1.0F;
      for (int axis = 0; axis < 3; ++axis) {
        const Vec3 offset{
            axis == 0 ? 1.0F : 0.5F,
            axis == 1 ? 1.0F : 0.5F,
            axis == 2 ? 1.0F : 0.5F};
        const float gx = particle.position.x / grid.h - offset.x;
        const float gy = particle.position.y / grid.h - offset.y;
        const float gz = particle.position.z / grid.h - offset.z;
        const int bx = static_cast<int>(std::floor(gx));
        const int by = static_cast<int>(std::floor(gy));
        const int bz = static_cast<int>(std::floor(gz));
        const float fx = gx - std::floor(gx);
        const float fy = gy - std::floor(gy);
        const float fz = gz - std::floor(gz);

        float weightSum = 0.0F;
        for (int dz = 0; dz < 2; ++dz)
          for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
              const int x = bx + dx;
              const int y = by + dy;
              const int z = bz + dz;
              if (!grid.inBounds(x, y, z) ||
                  grid.solid(x, y, z) ||
                  grid.solid(x + (axis == 0 ? 1 : 0),
                             y + (axis == 1 ? 1 : 0),
                             z + (axis == 2 ? 1 : 0))) {
                continue;
              }
              const float wx = dx == 0 ? 1.0F - fx : fx;
              const float wy = dy == 0 ? 1.0F - fy : fy;
              const float wz = dz == 0 ? 1.0F - fz : fz;
              weightSum += wx * wy * wz;
            }
        if (weightSum <= 0.0F) continue;

        for (int dz = 0; dz < 2; ++dz)
          for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
              const int x = bx + dx;
              const int y = by + dy;
              const int z = bz + dz;
              if (!grid.inBounds(x, y, z)) continue;
              const int nx = x + (axis == 0 ? 1 : 0);
              const int ny = y + (axis == 1 ? 1 : 0);
              const int nz = z + (axis == 2 ? 1 : 0);
              if (grid.solid(x, y, z) || grid.solid(nx, ny, nz)) continue;
              const float wx = dx == 0 ? 1.0F - fx : fx;
              const float wy = dy == 0 ? 1.0F - fy : fy;
              const float wz = dz == 0 ? 1.0F - fz : fz;
              const float weight =
                  wx * wy * wz / weightSum * temporalWeight;
              const auto id = grid.index(x, y, z);
              const float velocity =
                  axis == 0 ? particle.velocity.x :
                  axis == 1 ? particle.velocity.y :
                              particle.velocity.z;
              buffers.velocity[id][axis] += velocity * weight;
              buffers.weight[id][axis] += weight;
            }
      }
    }
  });

  parallelFor(0, grid.cells, [&](std::size_t id) {
    for (std::size_t shard = 0; shard < shardCount; ++shard) {
      for (int axis = 0; axis < 3; ++axis) {
        grid.velocity[id][axis] += local[shard].velocity[id][axis];
        grid.weight[id][axis] += local[shard].weight[id][axis];
      }
    }
  });

  for (const Particle &particle : particles) {
    const float temporalWeight =
        stFlip && previousDt > 0.0F
            ? temporalKernel(-particle.residual / previousDt)
            : 1.0F;
    const int binX = static_cast<int>(std::floor(particle.position.x / grid.h));
    const int binY = static_cast<int>(std::floor(particle.position.y / grid.h));
    const int binZ = static_cast<int>(std::floor(particle.position.z / grid.h));
    if (!grid.inBounds(binX, binY, binZ)) continue;
    int occupancyX = binX;
    int occupancyY = binY;
    int occupancyZ = binZ;
    if (grid.solid(occupancyX, occupancyY, occupancyZ)) {
      float nearestDistance = std::numeric_limits<float>::max();
      occupancyX = -1;
      occupancyY = -1;
      occupancyZ = -1;
      for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
          for (int x = -1; x <= 1; ++x) {
            const int candidateX = binX + x;
            const int candidateY = binY + y;
            const int candidateZ = binZ + z;
            if (grid.solid(candidateX, candidateY, candidateZ)) continue;
            const float dx =
                (static_cast<float>(candidateX) + 0.5F) * grid.h -
                particle.position.x;
            const float dy =
                (static_cast<float>(candidateY) + 0.5F) * grid.h -
                particle.position.y;
            const float dz =
                (static_cast<float>(candidateZ) + 0.5F) * grid.h -
                particle.position.z;
            const float distance = dx * dx + dy * dy + dz * dz;
            if (distance < nearestDistance) {
              nearestDistance = distance;
              occupancyX = candidateX;
              occupancyY = candidateY;
              occupancyZ = candidateZ;
            }
          }
    }
    if (grid.inBounds(occupancyX, occupancyY, occupancyZ)) {
      const auto phaseId =
          grid.index(occupancyX, occupancyY, occupancyZ);
      ++grid.count[phaseId];
      if (stFlip) grid.phase[phaseId] += temporalWeight;
    }
  }

  parallelFor(0, grid.cells, [&grid, &particles, stFlip](std::size_t id) {
    if (grid.type[id] == 2) return;
    for (int axis = 0; axis < 3; ++axis) {
      if (grid.weight[id][axis] > 0.0F)
        grid.velocity[id][axis] /= grid.weight[id][axis];
      else
        grid.velocity[id][axis] = 0.0F;
      grid.preForce[id][axis] = grid.velocity[id][axis];
    }
    if (grid.count[id] > 0) {
      if (stFlip) {
        const double restParticles =
            static_cast<double>(particles.size()) *
            (grid.h * grid.h * grid.h) / kDamBlockVolume;
        const double normalizedPhase =
            grid.phase[id] / std::max(restParticles * 0.5, 1.0);
        grid.phase[id] =
            std::min(static_cast<float>(std::sqrt(normalizedPhase)), 1.0F);
        if (grid.phase[id] >= 0.5F) grid.type[id] = 1;
      } else {
        grid.type[id] = 1;
      }
    }
  });
}

void applyForcesAndDivergence(Grid &grid, float dt) {
  parallelFor(0, grid.cells, [&grid, dt](std::size_t id) {
    const uint32_t z = static_cast<uint32_t>(id / (grid.n * grid.n));
    const uint32_t y = static_cast<uint32_t>((id / grid.n) % grid.n);
    const uint32_t x = static_cast<uint32_t>(id % grid.n);
    if (grid.type[id] == 2) {
      grid.velocity[id] = {0.0F, 0.0F, 0.0F};
      grid.preForce[id] = {0.0F, 0.0F, 0.0F};
      return;
    }
    for (int axis = 0; axis < 3; ++axis) {
      const int nx = static_cast<int>(x) + (axis == 0 ? 1 : 0);
      const int ny = static_cast<int>(y) + (axis == 1 ? 1 : 0);
      const int nz = static_cast<int>(z) + (axis == 2 ? 1 : 0);
      if (!grid.inBounds(nx, ny, nz) ||
          grid.solid(static_cast<int>(x), static_cast<int>(y),
                     static_cast<int>(z)) ||
          grid.solid(nx, ny, nz) ||
          grid.weight[id][axis] <= 0.0F) {
        grid.velocity[id][axis] = 0.0F;
        grid.preForce[id][axis] = 0.0F;
        continue;
      }
      if (axis == 1 &&
          (grid.count[id] > 0 ||
           grid.count[grid.index(nx, ny, nz)] > 0)) {
        grid.velocity[id][axis] += kGravity * dt;
      }
    }
  });

  parallelFor(0, grid.cells, [&grid](std::size_t id) {
    const uint32_t z = static_cast<uint32_t>(id / (grid.n * grid.n));
    const uint32_t y = static_cast<uint32_t>((id / grid.n) % grid.n);
    const uint32_t x = static_cast<uint32_t>(id % grid.n);
    if (grid.type[id] != 1) {
      grid.divergence[id] = 0.0F;
      return;
    }
    float divergence = 0.0F;
    const auto face = [&grid](int cx, int cy, int cz, int axis) {
      if (!grid.inBounds(cx, cy, cz)) return 0.0F;
      const int nx = cx + (axis == 0 ? 1 : 0);
      const int ny = cy + (axis == 1 ? 1 : 0);
      const int nz = cz + (axis == 2 ? 1 : 0);
      if (!grid.inBounds(nx, ny, nz)) return 0.0F;
      const auto cid = grid.index(cx, cy, cz);
      const auto nid = grid.index(nx, ny, nz);
      if (grid.type[cid] == 2 || grid.type[nid] == 2 ||
          (grid.type[cid] == 0 && grid.type[nid] == 0)) return 0.0F;
      return grid.velocity[cid][axis];
    };
    divergence += face(static_cast<int>(x), static_cast<int>(y),
                       static_cast<int>(z), 0);
    divergence -= face(static_cast<int>(x) - 1, static_cast<int>(y),
                       static_cast<int>(z), 0);
    divergence += face(static_cast<int>(x), static_cast<int>(y),
                       static_cast<int>(z), 1);
    divergence -= face(static_cast<int>(x), static_cast<int>(y) - 1,
                       static_cast<int>(z), 1);
    divergence += face(static_cast<int>(x), static_cast<int>(y),
                       static_cast<int>(z), 2);
    divergence -= face(static_cast<int>(x), static_cast<int>(y),
                       static_cast<int>(z) - 1, 2);
    grid.divergence[id] = divergence / grid.h;
  });
}

void recomputeDivergence(Grid &grid) {
  parallelFor(0, grid.cells, [&grid](std::size_t id) {
    const uint32_t z = static_cast<uint32_t>(id / (grid.n * grid.n));
    const uint32_t y =
        static_cast<uint32_t>((id / grid.n) % grid.n);
    const uint32_t x = static_cast<uint32_t>(id % grid.n);
    if (grid.type[id] != 1) {
      grid.divergence[id] = 0.0F;
      return;
    }

    const auto face = [&grid](int cx, int cy, int cz, int axis) {
      if (!grid.inBounds(cx, cy, cz)) return 0.0F;
      const int nx = cx + (axis == 0 ? 1 : 0);
      const int ny = cy + (axis == 1 ? 1 : 0);
      const int nz = cz + (axis == 2 ? 1 : 0);
      if (!grid.inBounds(nx, ny, nz)) return 0.0F;
      const auto cid = grid.index(cx, cy, cz);
      const auto nid = grid.index(nx, ny, nz);
      if (grid.type[cid] == 2 || grid.type[nid] == 2 ||
          (grid.type[cid] == 0 && grid.type[nid] == 0)) return 0.0F;
      return grid.velocity[cid][axis];
    };

    float divergence = 0.0F;
    divergence += face(static_cast<int>(x), static_cast<int>(y),
                       static_cast<int>(z), 0);
    divergence -= face(static_cast<int>(x) - 1, static_cast<int>(y),
                       static_cast<int>(z), 0);
    divergence += face(static_cast<int>(x), static_cast<int>(y),
                       static_cast<int>(z), 1);
    divergence -= face(static_cast<int>(x), static_cast<int>(y) - 1,
                       static_cast<int>(z), 1);
    divergence += face(static_cast<int>(x), static_cast<int>(y),
                       static_cast<int>(z), 2);
    divergence -= face(static_cast<int>(x), static_cast<int>(y),
                       static_cast<int>(z) - 1, 2);
    grid.divergence[id] = divergence / grid.h;
  });
}

void pressureSolve(Grid &grid, float dt, uint32_t iterations,
                   bool stFlip) {
  std::fill(grid.pressure.begin(), grid.pressure.end(), 0.0F);
  for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
    parallelFor(0, grid.cells, [&grid, dt, stFlip](std::size_t id) {
      const uint32_t z = static_cast<uint32_t>(id / (grid.n * grid.n));
      const uint32_t y = static_cast<uint32_t>((id / grid.n) % grid.n);
      const uint32_t x = static_cast<uint32_t>(id % grid.n);
      if (grid.type[id] != 1) {
        grid.pressureNext[id] = 0.0F;
        return;
      }
      float sum = 0.0F;
      float diagonal = 0.0F;
      const int offsets[6][3] = {
          {1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
          {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
      for (const auto &offset : offsets) {
        const int nx = static_cast<int>(x) + offset[0];
        const int ny = static_cast<int>(y) + offset[1];
        const int nz = static_cast<int>(z) + offset[2];
        if (!grid.inBounds(nx, ny, nz)) continue;
        const auto nid = grid.index(nx, ny, nz);
        const float beta =
            stFlip
                ? 0.5F * (grid.phase[id] + grid.phase[nid])
                : 1.0F;
        if (grid.type[nid] == 1) {
          sum += beta * grid.pressure[nid];
          diagonal += beta;
        } else if (grid.type[nid] == 0) {
          diagonal += beta;
        }
      }
      if (diagonal == 0.0F) {
        grid.pressureNext[id] = 0.0F;
      } else {
        const float rhs =
            grid.divergence[id] * grid.h * grid.h / dt;
        grid.pressureNext[id] = (sum - rhs) / diagonal;
      }
    });
    grid.pressure.swap(grid.pressureNext);
  }
}

void project(Grid &grid, float dt, bool stFlip) {
  parallelFor(0, grid.cells, [&grid, dt, stFlip](std::size_t id) {
    const uint32_t z = static_cast<uint32_t>(id / (grid.n * grid.n));
    const uint32_t y = static_cast<uint32_t>((id / grid.n) % grid.n);
    const uint32_t x = static_cast<uint32_t>(id % grid.n);
    for (int axis = 0; axis < 3; ++axis) {
      const int nx = static_cast<int>(x) + (axis == 0 ? 1 : 0);
      const int ny = static_cast<int>(y) + (axis == 1 ? 1 : 0);
      const int nz = static_cast<int>(z) + (axis == 2 ? 1 : 0);
      if (!grid.inBounds(nx, ny, nz)) {
        grid.velocity[id][axis] = 0.0F;
        continue;
      }
      const auto nid = grid.index(nx, ny, nz);
      if (grid.type[id] == 2 || grid.type[nid] == 2 ||
          (grid.type[id] == 0 && grid.type[nid] == 0)) {
        grid.velocity[id][axis] = 0.0F;
        continue;
      }
      const float current =
          grid.type[id] == 1 ? grid.pressure[id] : 0.0F;
      const float neighbor =
          grid.type[nid] == 1 ? grid.pressure[nid] : 0.0F;
      const float beta =
          stFlip
              ? 0.5F * (grid.phase[id] + grid.phase[nid])
              : 1.0F;
      grid.velocity[id][axis] -=
          dt * beta * (neighbor - current) / grid.h;
    }
  });
}

double gridKineticEnergy(const Grid &grid) {
  double energy = 0.0;
  for (std::size_t id = 0; id < grid.cells; ++id) {
    const int z = static_cast<int>(id / (grid.n * grid.n));
    const int y = static_cast<int>((id / grid.n) % grid.n);
    const int x = static_cast<int>(id % grid.n);
    for (int axis = 0; axis < 3; ++axis) {
      const int nx = x + (axis == 0 ? 1 : 0);
      const int ny = y + (axis == 1 ? 1 : 0);
      const int nz = z + (axis == 2 ? 1 : 0);
      if (!grid.inBounds(nx, ny, nz) || grid.solid(x, y, z) ||
          grid.solid(nx, ny, nz)) {
        continue;
      }
      const auto neighbor = grid.index(nx, ny, nz);
      if (grid.type[id] == 0 && grid.type[neighbor] == 0) continue;
      const double velocity = grid.velocity[id][axis];
      energy += 0.5 * velocity * velocity;
    }
  }
  return energy;
}

void g2p(Grid &grid, std::vector<Particle> &particles) {
  parallelFor(0, particles.size(), [&grid, &particles](std::size_t pi) {
    Particle &particle = particles[pi];
    for (int axis = 0; axis < 3; ++axis) {
      Vec3 offset{
          axis == 0 ? 1.0F : 0.5F,
          axis == 1 ? 1.0F : 0.5F,
          axis == 2 ? 1.0F : 0.5F};
      const float gx = particle.position.x / grid.h - offset.x;
      const float gy = particle.position.y / grid.h - offset.y;
      const float gz = particle.position.z / grid.h - offset.z;
      const int bx = static_cast<int>(std::floor(gx));
      const int by = static_cast<int>(std::floor(gy));
      const int bz = static_cast<int>(std::floor(gz));
      const float fx = gx - std::floor(gx);
      const float fy = gy - std::floor(gy);
      const float fz = gz - std::floor(gz);
      float pic = 0.0F;
      float pre = 0.0F;
      float total = 0.0F;
      for (int dz = 0; dz < 2; ++dz)
        for (int dy = 0; dy < 2; ++dy)
          for (int dx = 0; dx < 2; ++dx) {
            const int x = bx + dx;
            const int y = by + dy;
            const int z = bz + dz;
            if (!grid.inBounds(x, y, z)) continue;
            const int nx = x + (axis == 0 ? 1 : 0);
            const int ny = y + (axis == 1 ? 1 : 0);
            const int nz = z + (axis == 2 ? 1 : 0);
            if (!grid.inBounds(nx, ny, nz) ||
                grid.solid(x, y, z) || grid.solid(nx, ny, nz)) continue;
            const float wx = dx == 0 ? 1.0F - fx : fx;
            const float wy = dy == 0 ? 1.0F - fy : fy;
            const float wz = dz == 0 ? 1.0F - fz : fz;
            const float weight = wx * wy * wz;
            const auto id = grid.index(x, y, z);
            pic += grid.velocity[id][axis] * weight;
            pre += grid.preForce[id][axis] * weight;
            total += weight;
          }
      if (total > 0.0F) {
        pic /= total;
        pre /= total;
      }
      const float particleVelocity =
          axis == 0 ? particle.velocity.x :
          axis == 1 ? particle.velocity.y :
                      particle.velocity.z;
      const float flip = particleVelocity + pic - pre;
      const float mixed = 0.95F * flip + 0.05F * pic;
      if (axis == 0) particle.velocity.x = mixed;
      if (axis == 1) particle.velocity.y = mixed;
      if (axis == 2) particle.velocity.z = mixed;
    }
  });
}

void collideParticle(Grid &grid, Particle &particle, float dt) {
  const float epsilon = 0.001F;
  const float minBoundary = grid.h + epsilon;
  const float maxBoundary = 1.0F - grid.h - epsilon;
  particle.position.x =
      std::clamp(particle.position.x + particle.velocity.x * dt,
                 minBoundary, maxBoundary);
  particle.position.y =
      std::clamp(particle.position.y + particle.velocity.y * dt,
                 minBoundary, maxBoundary);
  particle.position.z =
      std::clamp(particle.position.z + particle.velocity.z * dt,
                 minBoundary, maxBoundary);

  if (particle.position.x <= minBoundary ||
      particle.position.x >= maxBoundary) particle.velocity.x = 0.0F;
  if (particle.position.y <= minBoundary ||
      particle.position.y >= maxBoundary) particle.velocity.y = 0.0F;
  if (particle.position.z <= minBoundary ||
      particle.position.z >= maxBoundary) particle.velocity.z = 0.0F;

  if (insideCube(particle.position)) {
    const float faceLeft = particle.position.x - kCubeMinX;
    const float faceRight = kCubeMaxX - particle.position.x;
    const float faceBottom = particle.position.y - kCubeMinY;
    const float faceTop = kCubeMaxY - particle.position.y;
    const float faceBack = particle.position.z - kCubeMinZ;
    const float faceFront = kCubeMaxZ - particle.position.z;
    const float nearest = std::min(
        {faceLeft, faceRight, faceBottom, faceTop, faceBack, faceFront});
    Vec3 normal{};
    if (nearest == faceLeft) normal.x = -1.0F;
    else if (nearest == faceRight) normal.x = 1.0F;
    else if (nearest == faceBottom) normal.y = -1.0F;
    else if (nearest == faceTop) normal.y = 1.0F;
    else if (nearest == faceBack) normal.z = -1.0F;
    else normal.z = 1.0F;
    particle.position.x += normal.x * (nearest + epsilon);
    particle.position.y += normal.y * (nearest + epsilon);
    particle.position.z += normal.z * (nearest + epsilon);
    const float inward =
        particle.velocity.x * normal.x +
        particle.velocity.y * normal.y +
        particle.velocity.z * normal.z;
    if (inward < 0.0F) {
      particle.velocity.x -= inward * normal.x;
      particle.velocity.y -= inward * normal.y;
      particle.velocity.z -= inward * normal.z;
    }
  }

  if (insideCone(particle.position)) {
    const float dx = particle.position.x - kConeCenter[0];
    const float dz = particle.position.z - kConeCenter[1];
    const float radial = std::sqrt(dx * dx + dz * dz);
    const float radialDirectionX =
        radial > 1.0e-6F ? dx / radial : 1.0F;
    const float radialDirectionZ =
        radial > 1.0e-6F ? dz / radial : 0.0F;
    const float localHeight = particle.position.y;
    const float radiusAtHeight =
        kConeRadius * (1.0F - localHeight / kConeHeight);
    const float coneSlope = kConeRadius / kConeHeight;
    Vec3 normal{radialDirectionX, coneSlope, radialDirectionZ};
    const float length = std::sqrt(normal.x * normal.x +
                                   normal.y * normal.y +
                                   normal.z * normal.z);
    normal.x /= length;
    normal.y /= length;
    normal.z /= length;
    const float penetration =
        (radiusAtHeight - radial) /
        std::sqrt(1.0F + coneSlope * coneSlope);
    particle.position.x += normal.x * (penetration + epsilon);
    particle.position.y += normal.y * (penetration + epsilon);
    particle.position.z += normal.z * (penetration + epsilon);
    const float inward =
        particle.velocity.x * normal.x +
        particle.velocity.y * normal.y +
        particle.velocity.z * normal.z;
    if (inward < 0.0F) {
      particle.velocity.x -= inward * normal.x;
      particle.velocity.y -= inward * normal.y;
      particle.velocity.z -= inward * normal.z;
    }
  }
}

double divergenceRms(Grid &grid) {
  double sum = 0.0;
  std::size_t fluid = 0;
  for (std::size_t id = 0; id < grid.cells; ++id)
    if (grid.type[id] == 1) {
      sum += static_cast<double>(grid.divergence[id]) *
             grid.divergence[id];
      ++fluid;
    }
  return fluid == 0 ? 0.0 : std::sqrt(sum / fluid);
}

double occupiedVolume(Grid &grid, size_t particleCount) {
  double occupied = 0.0;
  const double restParticles =
      static_cast<double>(particleCount) *
      (grid.h * grid.h * grid.h) /
      kDamBlockVolume;
  for (std::size_t id = 0; id < grid.cells; ++id)
    if (grid.type[id] != 2) {
      occupied += std::min(static_cast<double>(grid.count[id]) /
                           std::max(restParticles, 1.0), 1.0);
    }
  return occupied * grid.h * grid.h * grid.h;
}

struct Metrics {
  float maxSpeed = 0.0F;
  double meanX = 0.0F;
  double meanY = 0.0F;
  double meanZ = 0.0F;
};

Metrics collectMetrics(const std::vector<Particle> &particles) {
  Metrics metrics;
  double sumX = 0.0;
  double sumY = 0.0;
  double sumZ = 0.0;
  for (const auto &particle : particles) {
    sumX += particle.position.x;
    sumY += particle.position.y;
    sumZ += particle.position.z;
    const float speed =
        std::sqrt(particle.velocity.x * particle.velocity.x +
                  particle.velocity.y * particle.velocity.y +
                  particle.velocity.z * particle.velocity.z);
    metrics.maxSpeed = std::max(metrics.maxSpeed, speed);
  }
  if (!particles.empty()) {
    metrics.meanX = sumX / particles.size();
    metrics.meanY = sumY / particles.size();
    metrics.meanZ = sumZ / particles.size();
  }
  return metrics;
}

int parseGrid(const char *value) {
  const int grid = std::stoi(value);
  if (grid != 24 && grid != 32 && grid != 40) return -1;
  return grid;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::cerr
        << "Usage: cg_cpu_flip_benchmark <particles> <steps> <target-cfl> "
           "<output.csv> [grid-resolution 24|32|40] [jacobi-iterations] "
           "[method: standard|st-flip]\n";
    return 2;
  }

  try {
    const std::size_t particleCount = std::stoull(argv[1]);
    const uint32_t steps = std::stoul(argv[2]);
    const float targetCfl = std::stof(argv[3]);
    if (particleCount == 0 || particleCount > 500000 ||
        steps == 0 || !std::isfinite(targetCfl) || targetCfl <= 0.0F) {
      throw std::invalid_argument("Invalid benchmark parameters");
    }
    const int gridResolution =
        argc >= 6 ? parseGrid(argv[5]) : 24;
    const uint32_t jacobiIterations =
        argc >= 7 ? std::stoul(argv[6]) : 40;
    const std::string method =
        argc >= 8 ? std::string(argv[7]) : "standard";
    const bool stFlip = method == "st-flip";
    if (method != "standard" && method != "st-flip") {
      throw std::invalid_argument("Unknown benchmark method");
    }
    if (gridResolution < 0 || jacobiIterations == 0) {
      throw std::invalid_argument("Invalid grid or Jacobi iteration count");
    }

    Grid grid(static_cast<uint32_t>(gridResolution));
    std::vector<Particle> particles(particleCount);
    std::mt19937 random(2110479U);
    std::uniform_real_distribution<float> x(0.12F, 0.42F);
    std::uniform_real_distribution<float> y(0.12F, 0.68F);
    std::uniform_real_distribution<float> z(0.12F, 0.88F);
    for (Particle &particle : particles) {
      do {
        particle.position = {x(random), y(random), z(random)};
      } while (insideObstacle(particle.position));
      particle.velocity = {0.0F, 0.0F, 0.0F};
    }

    clearGrid(grid);
    p2g(grid, particles, stFlip, 0.01F);
    const double initialVolume = occupiedVolume(grid, particleCount);
    if (initialVolume <= 0.0) {
      throw std::runtime_error("Initial CPU volume estimate is zero");
    }
    std::filesystem::path output(argv[4]);
    std::ofstream csv(output, std::ios::out | std::ios::trunc);
    if (!csv) throw std::runtime_error("Could not open CPU benchmark CSV");
    csv << "# mode=cpu-" << (stFlip ? "st-flip" : "flip")
        << "-multithreaded,scene=3d-dam-break-with-cube-and-cone,"
        << "domain=1x1x1,particle_count=" << particleCount
        << ",steps=" << steps
        << ",target_cfl=" << targetCfl
        << ",grid=" << gridResolution << 'x' << gridResolution << 'x'
        << gridResolution
        << ",pressure_iterations=" << jacobiIterations
        << ",solver=standalone-cpu-" << (stFlip ? "st-flip" : "standard-flip")
        << "-95flip-5pic\n";
    csv << "# thread_count=" << executor().workerCount()
        << ",volume_estimator=occupied-cell-density-estimate"
        << ",rest_density_reference_volume=" << kDamBlockVolume
        << ",initial_fluid_volume=" << initialVolume << '\n';
    csv << "step,dt,max_speed,cfl,initial_fluid_volume,"
           "estimated_fluid_volume,volume_loss_percent,"
           "pre_projection_divergence_rms,"
           "post_projection_divergence_rms,"
           "grid_kinetic_energy_pre_projection,"
           "grid_kinetic_energy_post_projection,"
           "projection_kinetic_energy_change_percent,step_wall_time_ms,"
           "particle_throughput_mparticles_sec\n";

    float dt = 0.01F;
    double meanStepMs = 0.0;
    double measuredVolumeErrorMean = 0.0;
    double measuredVolumeErrorMax = 0.0;
    float measuredCflMean = 0.0F;
    float measuredCflMax = 0.0F;
    double meanPreDivergence = 0.0;
    double meanPostDivergence = 0.0;
    double meanStepThroughput = 0.0;

    for (uint32_t step = 0; step < steps; ++step) {
      const auto stepStart = std::chrono::steady_clock::now();
      clearGrid(grid);
      p2g(grid, particles, stFlip, dt);
      applyForcesAndDivergence(grid, dt);
      const double preDivergence = divergenceRms(grid);
      const double preProjectionEnergy = gridKineticEnergy(grid);
      pressureSolve(grid, dt, jacobiIterations, stFlip);
      project(grid, dt, stFlip);
      const double postProjectionEnergy = gridKineticEnergy(grid);
      recomputeDivergence(grid);
      const double postDivergence = divergenceRms(grid);
      g2p(grid, particles);
      if (stFlip) {
        std::uniform_real_distribution<float> jitter(-0.5F, 0.5F);
        for (Particle &particle : particles) {
          const float speed = std::sqrt(
              particle.velocity.x * particle.velocity.x +
              particle.velocity.y * particle.velocity.y +
              particle.velocity.z * particle.velocity.z);
          const float localCfl = speed * dt / grid.h;
          const float smooth =
              std::clamp(localCfl, 0.0F, 1.0F);
          particle.jitterStrength =
              smooth * smooth * (3.0F - 2.0F * smooth);
          const float xi = jitter(random);
          const float actualDt =
              std::clamp(dt + particle.residual +
                             particle.jitterStrength * xi * dt,
                         0.0F, 2.0F * dt);
          particle.residual =
              dt + particle.residual - actualDt;
          collideParticle(grid, particle, actualDt);
        }
      } else {
        parallelFor(0, particles.size(),
                    [&grid, &particles, dt](std::size_t i) {
          collideParticle(grid, particles[i], dt);
        });
      }
      const Metrics metrics = collectMetrics(particles);
      const float cfl = metrics.maxSpeed * dt * gridResolution;
      const double volume = occupiedVolume(grid, particleCount);
      const double volumeLoss =
          std::abs(volume - initialVolume) / initialVolume * 100.0;
      const double projectionEnergyChange =
          preProjectionEnergy > std::numeric_limits<double>::epsilon()
              ? (postProjectionEnergy - preProjectionEnergy) /
                    preProjectionEnergy * 100.0
              : std::numeric_limits<double>::quiet_NaN();
      const auto stepEnd = std::chrono::steady_clock::now();
      const double stepMs =
          std::chrono::duration<double, std::milli>(stepEnd - stepStart).count();
      const double throughput =
          particles.size() / std::max(stepMs / 1000.0, 1.0e-9) / 1.0e6;

      csv << step + 1 << ',' << dt << ',' << metrics.maxSpeed << ','
          << cfl << ',' << initialVolume << ',' << volume << ','
          << volumeLoss << ',' << preDivergence << ',' << postDivergence
          << ',' << preProjectionEnergy << ',' << postProjectionEnergy
          << ',' << projectionEnergyChange << ',' << stepMs << ','
          << throughput << '\n';

      meanStepMs += stepMs;
      measuredVolumeErrorMean += volumeLoss;
      measuredVolumeErrorMax = std::max(measuredVolumeErrorMax, volumeLoss);
      measuredCflMean += cfl;
      measuredCflMax = std::max(measuredCflMax, cfl);
      meanPreDivergence += preDivergence;
      meanPostDivergence += postDivergence;
      meanStepThroughput += throughput;

      if (metrics.maxSpeed > 0.0F) {
        const float targetCellDisplacement =
            targetCfl / static_cast<float>(gridResolution);
        const float predictedDt =
            2.0F * targetCellDisplacement /
            (metrics.maxSpeed +
             std::sqrt(metrics.maxSpeed * metrics.maxSpeed +
                       4.0F * std::abs(kGravity) *
                           targetCellDisplacement));
        dt = std::clamp(predictedDt, 0.0001F, 0.1F);
      }
      if (!csv) throw std::runtime_error("Failed while writing CPU CSV");
    }
    csv.flush();

    const Metrics finalMetrics = collectMetrics(particles);
    const double meanPre =
        meanPreDivergence / steps;
    const double meanPost =
        meanPostDivergence / steps;
    const double reduction =
        meanPre > 0.0
            ? (meanPre - meanPost) / meanPre * 100.0
            : 0.0;
    std::cout << "CPU FLIP benchmark complete\n"
              << "Particles: " << particleCount << '\n'
              << "Steps: " << steps << '\n'
              << "Grid: " << gridResolution << 'x' << gridResolution
              << 'x' << gridResolution << '\n'
              << "Jacobi iterations: " << jacobiIterations << '\n'
              << "Mean step wall time: "
              << meanStepMs / steps << " ms\n"
              << "Mean throughput: "
              << meanStepThroughput / steps << " Mparticles/s\n"
              << "Measured CFL mean/max: "
              << measuredCflMean / steps << "/" << measuredCflMax << '\n'
              << "Mean/max occupied-volume error: "
              << measuredVolumeErrorMean / steps << "%/"
              << measuredVolumeErrorMax << "%\n"
              << "Mean divergence RMS before/after: "
              << meanPre << "/" << meanPost
              << " (" << reduction << "% reduction)\n"
              << "Final mean position: ("
              << finalMetrics.meanX << ", "
              << finalMetrics.meanY << ", "
              << finalMetrics.meanZ << ")\n"
              << "CSV: " << std::filesystem::absolute(output) << '\n';
  } catch (const std::exception &error) {
    std::cerr << "CPU FLIP benchmark failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
