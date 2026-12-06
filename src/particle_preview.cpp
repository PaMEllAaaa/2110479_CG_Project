#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "imgui.h"
#include "imgui_impl_vulkan.h"
#include "imgui_impl_win32.h"

#include "dam_break_scene.h"
#include "fluid_volume.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(
    HWND window, UINT message, WPARAM wParam, LPARAM lParam);

// Volume-metric samples per axis: at least 80, and a multiple of the
// simulation grid so its one-cell solid walls fall on sample faces.
constexpr uint32_t fluidVolumeSamples(uint32_t gridResolution) {
  return gridResolution * ((80U + gridResolution - 1U) / gridResolution);
}
constexpr double kFluidVolumeKernelRadius = 0.04;

namespace {

void checkVk(VkResult result, const char *operation) {
  if (result != VK_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed: " +
                             std::to_string(static_cast<int>(result)));
  }
}

std::vector<uint32_t> readSpirv(const char *path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error(std::string("Cannot open shader: ") + path);
  const auto bytes = file.tellg();
  if (bytes <= 0 || bytes % 4 != 0) throw std::runtime_error("Invalid SPIR-V size.");
  std::vector<uint32_t> code(static_cast<size_t>(bytes) / 4);
  file.seekg(0);
  file.read(reinterpret_cast<char *>(code.data()), bytes);
  if (!file || code.front() != 0x07230203U) throw std::runtime_error("Invalid SPIR-V module.");
  return code;
}

// Counts the validation layer's errors and warnings for one run and writes
// every message to a log file, so a run's "0 errors" is recorded evidence.
// It must outlive the Vulkan instance: the layer reports during destruction.
class ValidationStats {
public:
  enum class State { Off, Active, LayerMissing };

  ~ValidationStats() { close(); }

  void openLog(const std::filesystem::path &path, const std::string &context) {
    std::lock_guard<std::mutex> lock(mutex_);
    logPath_ = path;
    log_.open(path, std::ios::out | std::ios::trunc);
    if (!log_) {
      std::cerr << "Could not open validation log: " << path.string() << '\n';
      return;
    }
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_s(&local, &now);
    log_ << "# cg_particle_preview validation log\n"
         << "# started=" << std::put_time(&local, "%Y-%m-%dT%H:%M:%S")
         << ',' << context << '\n';
    log_.flush();
  }

  void setState(State state) {
    std::lock_guard<std::mutex> lock(mutex_);
    state_ = state;
    if (log_) {
      log_ << "# validation=" << stateName(state) << '\n';
      log_.flush();
    }
  }

  void record(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
              VkDebugUtilsMessageTypeFlagsEXT type,
              const VkDebugUtilsMessengerCallbackDataEXT *data) {
    const bool error =
        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0;
    // Only validation-layer findings (validation and performance types)
    // count as errors/warnings. General messages come from the loader, e.g.
    // a duplicate third-party layer manifest, and say nothing about this app.
    const bool general =
        (type & (VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                 VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT)) == 0;
    (general ? generalMessages_ : error ? errors_ : warnings_)
        .fetch_add(1, std::memory_order_relaxed);
    const uint64_t total = errors() + warnings() + generalMessages() - 1U;
    const char *level = error ? "ERROR" : "WARNING";
    const char *kind =
        (type & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) != 0
            ? "validation"
        : (type & VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT) != 0
            ? "performance"
            : "general";
    const char *id = data && data->pMessageIdName ? data->pMessageIdName : "-";
    const char *text = data && data->pMessage ? data->pMessage : "";
    std::lock_guard<std::mutex> lock(mutex_);
    if (log_) {
      log_ << '[' << level << "][" << kind << "][" << id << "] " << text
           << '\n';
      log_.flush();
    }
    // The console gets the first few messages; the log keeps all of them.
    if (total < kConsoleMessageLimit) {
      std::cerr << "[Vulkan " << level << "] " << text << '\n';
    } else if (total == kConsoleMessageLimit) {
      std::cerr << "[Vulkan] further validation messages are only in "
                << logPath_.string() << '\n';
    }
  }

  // Writes the totals and closes the log. Call it after the renderer (and so
  // the Vulkan instance) is destroyed, so destruction messages are included.
  void close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (log_) {
      log_ << "# validation_errors=" << errors() << ",validation_warnings="
           << warnings() << ",general_messages=" << generalMessages()
           << '\n';
      log_.close();
    }
  }

  uint64_t errors() const { return errors_.load(std::memory_order_relaxed); }
  uint64_t warnings() const {
    return warnings_.load(std::memory_order_relaxed);
  }
  uint64_t generalMessages() const {
    return generalMessages_.load(std::memory_order_relaxed);
  }
  State state() const { return state_; }
  const std::filesystem::path &logPath() const { return logPath_; }

  static const char *stateName(State state) {
    switch (state) {
      case State::Off:
        return "off";
      case State::Active:
        return "active";
      case State::LayerMissing:
        return "layer-missing";
    }
    return "unknown";
  }

private:
  static constexpr uint64_t kConsoleMessageLimit = 20;
  std::atomic<uint64_t> errors_{0};
  std::atomic<uint64_t> warnings_{0};
  std::atomic<uint64_t> generalMessages_{0};
  std::mutex mutex_;
  std::ofstream log_;
  std::filesystem::path logPath_;
  State state_ = State::Off;
};

VKAPI_ATTR VkBool32 VKAPI_CALL validationCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT *data, void *userData) {
  if (userData != nullptr) {
    static_cast<ValidationStats *>(userData)->record(severity, type, data);
  } else if (data != nullptr && data->pMessage != nullptr) {
    std::cerr << "[Vulkan validation] " << data->pMessage << '\n';
  }
  return VK_FALSE;
}

struct Particle {
  std::array<float, 4> position;
  std::array<float, 4> velocity;
};
static_assert(sizeof(Particle) == 32);
struct SurfaceVertex {
  std::array<float, 4> position;
  std::array<float, 4> normal;
};
static_assert(sizeof(SurfaceVertex) == 32);

struct EnvironmentVertex {
  std::array<float, 3> position;
  std::array<float, 3> normal;
  std::array<float, 4> color;
};
static_assert(sizeof(EnvironmentVertex) == 40);

struct SimulationParameters {
  float dt, gravity, gridSpacing;
  int32_t gridX, gridY, gridZ;
  uint32_t frameCount, particleCount;
  float previousDt;
  uint32_t method;
  float phaseReferenceMass;
  uint32_t flags;  // bit 0: density correction
};
static_assert(sizeof(SimulationParameters) == 48);

enum class SimulationMethod : uint32_t {
  Standard = 0,
  StTemporalOnly = 1,
  StFlipNoPhase = 3,
  StFlipLinearSpace = 5,
  StFlip = 7,
};

enum class RenderMode {
  Surface,
  Particles,
};

const char *renderModeName(RenderMode mode) {
  switch (mode) {
    case RenderMode::Surface:
      return "surface";
    case RenderMode::Particles:
      return "particles";
  }
  throw std::invalid_argument("Invalid render mode value.");
}

const char *simulationMethodName(SimulationMethod method) {
  switch (method) {
    case SimulationMethod::Standard:
      return "standard-flip-pic-baseline";
    case SimulationMethod::StTemporalOnly:
      return "st-temporal-only";
    case SimulationMethod::StFlipNoPhase:
      return "st-no-phase";
    case SimulationMethod::StFlipLinearSpace:
      return "st-flip-linear-space";
    case SimulationMethod::StFlip:
      return "st-flip";
  }
  throw std::invalid_argument("Invalid simulation method value.");
}

constexpr float kGravity = 9.8F;
constexpr size_t kDensitySliceCount = 16;
constexpr uint32_t kGpuTimestampQueryCount = 19;
constexpr uint32_t kComputeTimestampQueryCount = 13;
constexpr size_t kGpuPassTimingCount = 18;
constexpr size_t kGpuFrameTimingIndex = 17;
constexpr size_t kGpuPassGroupCount = 7;
// Jacobi iterations of the density-correction solve (see density_*.comp).
constexpr uint32_t kDensityCorrectionIterations = 20;
constexpr uint32_t kSustainedPreviewWarmupFrames = 120;
constexpr float kSustainedPreviewDt = 1.0F / 60.0F;
enum GpuPassIndex : size_t {
  kGridClearPass = 0,
  kP2GBinPass = 1,
  kP2GGatherPass = 2,
  kGridNormalizePass = 3,
  kDensityCorrectionPass = 4,
  kDivergencePass = 5,
  kPressureClearPass = 6,
  kJacobiPass = 7,
  kProjectionPass = 8,
  kG2PPass = 9,
  kAdvectionPass = 10,
};
constexpr std::array<const char *, kGpuPassTimingCount> kGpuPassNames{
    "grid_clear", "p2g_bin", "p2g_gather", "grid_normalize",
    "density_correction", "divergence",
    "pressure_clear", "jacobi", "projection", "g2p", "advection",
    "surface_clear", "surface_splat", "surface_blur", "surface_extract",
    "environment_draw", "surface_draw", "total_frame"};
constexpr size_t kSurfaceDrawPassIndex = 16;
constexpr std::array<const char *, kGpuPassGroupCount> kGpuPassGroupNames{
    "p2g", "grid_operations", "pressure_solve", "projection", "g2p",
    "advection", "density_correction"};

const char *gpuPassName(size_t index, RenderMode renderMode) {
  if (index == kSurfaceDrawPassIndex &&
      renderMode == RenderMode::Particles) {
    return "particles_draw";
  }
  return kGpuPassNames[index];
}

std::array<double, kGpuPassGroupCount> groupGpuPassTimes(
    const std::array<double, kGpuPassTimingCount> &passTimes) {
  return {
      passTimes[kP2GBinPass] + passTimes[kP2GGatherPass],
      passTimes[kGridClearPass] + passTimes[kGridNormalizePass] +
          passTimes[kDivergencePass],
      passTimes[kPressureClearPass] + passTimes[kJacobiPass],
      passTimes[kProjectionPass],
      passTimes[kG2PPass],
      passTimes[kAdvectionPass],
      passTimes[kDensityCorrectionPass],
  };
}
// Memory-traffic model of one simulation step (tools/bandwidth_model.py has
// the same model and the full description; keep the two in sync). Each
// dispatch counts the footprint of the buffers it touches: an element read
// counts once, written once, read-modify-write twice, a particle access the
// whole 32-byte struct. Cached re-reads inside a dispatch (P2G neighbour
// bins, RK3 sub-steps) are not counted, so bytes / GPU time is a lower bound
// on the rate the kernels move data, not DRAM traffic.
constexpr const char *kTrafficModelVersion = "footprint-v2";
struct StepTrafficModel {
  std::array<double, kGpuPassGroupCount> groupBytes{};
  double hostVisibleBytes = 0.0;  // mapped buffers: system RAM on the 4060
  double deviceLocalBytes = 0.0;  // P2G bin buffers in VRAM
  double totalBytes() const { return hostVisibleBytes + deviceLocalBytes; }
};

StepTrafficModel stepTrafficModel(size_t particles, uint32_t cells,
                                  uint32_t jacobiIterations,
                                  bool densityCorrection) {
  const double n = static_cast<double>(particles);
  const double c = static_cast<double>(cells);
  const double p = 32.0 * n;   // particle buffer
  const double vec = 16.0 * c; // one vec3 grid buffer (std430)
  const double sc = 4.0 * c;   // one scalar grid buffer
  constexpr double extrapolationLayers = 2.0;
  const double gridClearHost = 2.0 * sc + 2.0 * vec;
  const double gridClearDevice = sc;
  const double binHost = p + 3.0 * sc;
  const double binDevice = 2.0 * sc + 20.0 * n;
  const double gatherHost = p + sc + 2.0 * vec;
  const double gatherDevice = sc + 20.0 * n;
  const double normalizeHost = 2.0 * sc + 5.0 * vec;
  const double divergenceHost = vec + 2.0 * sc;
  const double pressureClearHost = 2.0 * sc;
  const double jacobiHost = jacobiIterations * (4.0 * sc + vec);
  const double projectionHost =
      (2.0 * sc + 3.0 * vec) + extrapolationLayers * (sc + 4.0 * vec);
  const double g2pHost = 2.0 * vec + sc + 2.0 * p;
  const double advectionHost = vec + sc + 2.0 * p;
  const double densityHost =
      densityCorrection
          ? 7.0 * sc + kDensityCorrectionIterations * 4.0 * sc + 2.0 * p
          : 0.0;
  StepTrafficModel model;
  model.groupBytes = {
      binHost + binDevice + gatherHost + gatherDevice,
      gridClearHost + gridClearDevice + normalizeHost + divergenceHost,
      pressureClearHost + jacobiHost,
      projectionHost,
      g2pHost,
      advectionHost,
      densityHost,
  };
  model.hostVisibleBytes = gridClearHost + binHost + gatherHost +
                           normalizeHost + divergenceHost +
                           pressureClearHost + jacobiHost + projectionHost +
                           g2pHost + advectionHost + densityHost;
  model.deviceLocalBytes = gridClearDevice + binDevice + gatherDevice;
  return model;
}

// CSV comment fields describing the traffic model of this run.
std::string trafficModelReport(const StepTrafficModel &model) {
  std::ostringstream out;
  out << std::setprecision(12) << "bandwidth_model=" << kTrafficModelVersion
      << ",model_step_bytes=" << model.totalBytes()
      << ",model_host_visible_bytes=" << model.hostVisibleBytes
      << ",model_device_local_bytes=" << model.deviceLocalBytes;
  for (size_t group = 0; group < kGpuPassGroupCount; ++group) {
    out << ",model_" << kGpuPassGroupNames[group]
        << "_bytes=" << model.groupBytes[group];
  }
  return out.str();
}

// Header names of the bandwidth and throughput columns.
void writeBandwidthHeader(std::ostream &out) {
  out << ",particle_throughput_Mparticles_per_s,effective_bandwidth_GBps";
  for (const char *groupName : kGpuPassGroupNames) {
    out << ',' << groupName << "_effective_GBps";
  }
}

// Values for writeBandwidthHeader(). Throughput is particles per GPU frame
// time; effective bandwidth divides the model's bytes by the simulation
// passes' GPU time (whole step, and per group). NA where a group did not run.
void writeBandwidthColumns(
    std::ostream &out, const StepTrafficModel &model, size_t particles,
    double gpuFrameMs,
    const std::array<double, kGpuPassGroupCount> &groupMs) {
  double simulationMs = 0.0;
  double simulationBytes = 0.0;
  for (size_t group = 0; group < kGpuPassGroupCount; ++group) {
    if (groupMs[group] > 0.0) {
      simulationMs += groupMs[group];
      simulationBytes += model.groupBytes[group];
    }
  }
  out << ',' << static_cast<double>(particles) / (gpuFrameMs * 1.0e3);
  if (simulationMs > 0.0) {
    out << ',' << simulationBytes / (simulationMs * 1.0e6);
  } else {
    out << ",NA";
  }
  for (size_t group = 0; group < kGpuPassGroupCount; ++group) {
    if (groupMs[group] > 0.0 && model.groupBytes[group] > 0.0) {
      out << ',' << model.groupBytes[group] / (groupMs[group] * 1.0e6);
    } else {
      out << ",NA";
    }
  }
}

// Owns the Win32 Vulkan surface, swapchain, dynamic-rendering pipeline, and point buffer.
class PointRenderer {
public:
  ~PointRenderer() { cleanup(); }
  PointRenderer(const PointRenderer &) = delete;
  PointRenderer &operator=(const PointRenderer &) = delete;
  PointRenderer() = default;

  void initialize(HWND window, size_t particleCount, uint32_t gridResolution,
                  uint32_t pressureIterations, bool damBreakBenchmark,
                  bool renderEnabled, bool collectParticleMetrics,
                  bool enableProfiling, bool enableValidation,
                  SimulationMethod method, RenderMode renderMode,
                  ValidationStats *validationStats) {
    window_ = window;
    validationStats_ = validationStats;
    damBreakScene_ = damBreakBenchmark;
    clampDt_ = !damBreakBenchmark;
    char densityValue[8]{};
    if (GetEnvironmentVariableA("CG_DENSITY_CORRECTION", densityValue,
                                sizeof(densityValue)) > 0) {
      densityCorrection_ = std::string(densityValue) != "0";
    }
    particleCount_ = particleCount;
    gridResolution_ = gridResolution;
    pressureIterations_ = pressureIterations;
    gridSpacing_ = 1.0F / static_cast<float>(gridResolution_);
    phaseReferenceMass_ = static_cast<float>(
        static_cast<double>(particleCount_) * gridSpacing_ * gridSpacing_ *
        gridSpacing_ / kAnalyticInitialFluidVolume);
    damBreakBenchmark_ = damBreakBenchmark;
    renderEnabled_ = renderEnabled;
    collectParticleMetrics_ = collectParticleMetrics;
    profilingEnabled_ = enableProfiling;
    validationEnabled_ = enableValidation;
    method_ = method;
    renderMode_ = renderMode;
    previousDt_ = 0.01F;
    createInstanceAndSurface();
    selectDevice();
    createDevice();
    if (renderEnabled_) {
      createSwapchain();
    }
    createSimulationBuffers();
    if (renderEnabled_) {
      createEnvironmentBuffer();
    }
    createSimulationPipelines();
    if (renderEnabled_) {
      if (renderMode_ == RenderMode::Particles) {
        createPipeline();
      } else {
        createSurfacePipeline();
      }
      createEnvironmentPipeline();
    }
    createCommandsAndSync();
  }

  // Returns false when the swapchain was out of date and nothing was
  // submitted (e.g. the window was minimized or the display changed).
  bool draw(float dt) {
    checkVk(vkWaitForFences(device_, 1, &frameFence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    auto &sim = *static_cast<SimulationParameters *>(mappedParameters_);
    sim.previousDt = previousDt_;
    sim.dt = clampDt_ ? std::clamp(dt, 1.0F / 500.0F, 1.0F / 30.0F) : dt;
    lastDt_ = sim.dt;
    sim.frameCount++;
    if (sim.dt > 0.0F) previousDt_ = sim.dt;
    uint32_t imageIndex = 0;
    if (renderEnabled_) {
      VkResult acquired = vkAcquireNextImageKHR(
          device_, swapchain_, UINT64_MAX, imageAvailable_, VK_NULL_HANDLE,
          &imageIndex);
      if (acquired == VK_ERROR_OUT_OF_DATE_KHR) return false;
      if (acquired != VK_SUCCESS && acquired != VK_SUBOPTIMAL_KHR) {
        checkVk(acquired, "vkAcquireNextImageKHR");
      }
    }

    checkVk(vkResetFences(device_, 1, &frameFence_), "vkResetFences");
    checkVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checkVk(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");
    if (profilingEnabled_) {
      vkCmdResetQueryPool(commandBuffer_, timestampQueryPool_, 0,
                          kGpuTimestampQueryCount);
      writeTimestamp(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
    }

    // Makes the CPU-updated simulation parameters visible to the compute pass.
    VkBufferMemoryBarrier2 parameterBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    parameterBarrier.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    parameterBarrier.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
    parameterBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    parameterBarrier.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
    parameterBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    parameterBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    parameterBarrier.buffer = parameterBuffer_;
    parameterBarrier.size = sizeof(SimulationParameters);
    VkBufferMemoryBarrier2 particleReuseBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    particleReuseBarrier.srcStageMask =
        VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    particleReuseBarrier.srcAccessMask =
        VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    if (renderEnabled_) {
      particleReuseBarrier.srcStageMask |=
          VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
      particleReuseBarrier.srcAccessMask |=
          VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    }
    particleReuseBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    particleReuseBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    particleReuseBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    particleReuseBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    particleReuseBarrier.buffer = particleBuffer_;
    particleReuseBarrier.size = VK_WHOLE_SIZE;
    const VkBufferMemoryBarrier2 preComputeBarriers[] = {
        parameterBarrier, particleReuseBarrier};
    VkDependencyInfo parameterDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    parameterDependency.bufferMemoryBarrierCount = 2;
    parameterDependency.pBufferMemoryBarriers = preComputeBarriers;
    vkCmdPipelineBarrier2(commandBuffer_, &parameterDependency);

    const uint32_t particleGroups = static_cast<uint32_t>((particleCount_ + 255) / 256);
    const uint32_t cellGroups = (gridCellCount_ + 255) / 256;
    dispatchPass(commandBuffer_, passPipelines_[0], particleSet_, cellGroups);
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 1);
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[1], particleSet_, particleGroups);
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 2);
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[2], particleSet_, cellGroups);
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 3);
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[3], particleSet_, cellGroups);
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 4);
    computeBarrier(commandBuffer_);
    recordDensityCorrection(cellGroups, particleGroups);
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 5);
    dispatchPass(commandBuffer_, passPipelines_[4], particleSet_, cellGroups);
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 6);
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[5], particleSet_, cellGroups);
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 7);
    computeBarrier(commandBuffer_);
    for (uint32_t iteration = 0; iteration < pressureIterations_; ++iteration) {
      const VkDescriptorSet set = (iteration & 1U) ? pressureSetB_ : particleSet_;
      dispatchPass(commandBuffer_, passPipelines_[6], set, cellGroups);
      computeBarrier(commandBuffer_);
    }
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 8);
    const VkDescriptorSet finalPressure =
        (pressureIterations_ & 1U) ? pressureSetB_ : particleSet_;
    dispatchPass(commandBuffer_, passPipelines_[7], finalPressure, cellGroups);
    // Extrapolate the projected velocity two layers into the air so G2P and
    // RK advection near the free surface read valid velocities. Timed as
    // part of the projection pass.
    for (size_t layer = 0; layer < 2; ++layer) {
      computeBarrier(commandBuffer_);
      dispatchPass(commandBuffer_,
                   passPipelines_[extrapolationPipelineBase_ + layer],
                   particleSet_, cellGroups);
    }
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 9);
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[8], particleSet_, particleGroups);
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 10);
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[9], particleSet_, particleGroups);
    writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 11);
    computeBarrier(commandBuffer_);

    if (renderEnabled_) {
      if (renderMode_ == RenderMode::Surface) {
        const uint32_t surfaceGroups = (surfaceCellCount_ + 255U) / 256U;
        const uint32_t surfaceCubeGroups = (surfaceCubeCount_ + 127U) / 128U;
        dispatchPass(commandBuffer_, passPipelines_[10], particleSet_,
                     surfaceGroups);
        writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 12);
        computeBarrier(commandBuffer_);
        dispatchPass(commandBuffer_, passPipelines_[11], particleSet_,
                     particleGroups);
        writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 13);
        computeBarrier(commandBuffer_);
        dispatchPass(commandBuffer_, passPipelines_[12], particleSet_,
                     surfaceGroups);
        writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 14);
        computeBarrier(commandBuffer_);
        dispatchPass(commandBuffer_, passPipelines_[13], particleSet_,
                     surfaceCubeGroups);
        writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 15);

        VkBufferMemoryBarrier2 surfaceBarriers[2]{};
        const VkBuffer surfaceBuffers[] = {
            surfaceMeshBuffer_, surfaceDrawCommandBuffer_};
        const VkDeviceSize surfaceBufferSizes[] = {
            VK_WHOLE_SIZE, sizeof(VkDrawIndirectCommand)};
        for (uint32_t index = 0; index < 2; ++index) {
          surfaceBarriers[index] = {
              VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
          surfaceBarriers[index].srcStageMask =
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
          surfaceBarriers[index].srcAccessMask =
              VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
          surfaceBarriers[index].dstStageMask =
              VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
              VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
          surfaceBarriers[index].dstAccessMask =
              VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
              VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
          surfaceBarriers[index].srcQueueFamilyIndex =
              VK_QUEUE_FAMILY_IGNORED;
          surfaceBarriers[index].dstQueueFamilyIndex =
              VK_QUEUE_FAMILY_IGNORED;
          surfaceBarriers[index].buffer = surfaceBuffers[index];
          surfaceBarriers[index].offset = 0;
          surfaceBarriers[index].size = surfaceBufferSizes[index];
        }
        VkDependencyInfo surfaceDependency{
            VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        surfaceDependency.bufferMemoryBarrierCount = 2;
        surfaceDependency.pBufferMemoryBarriers = surfaceBarriers;
        vkCmdPipelineBarrier2(commandBuffer_, &surfaceDependency);
      } else {
        for (uint32_t query = 12; query <= 15; ++query) {
          writeTimestamp(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, query);
        }
      }

      // Makes the final particle writes visible to the particle vertex shader.
      VkMemoryBarrier2 computeToVertex{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      computeToVertex.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      computeToVertex.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      computeToVertex.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
      computeToVertex.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
      VkDependencyInfo particleDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      particleDependency.memoryBarrierCount = 1;
      particleDependency.pMemoryBarriers = &computeToVertex;
      vkCmdPipelineBarrier2(commandBuffer_, &particleDependency);

    VkBufferMemoryBarrier2 environmentBarrier{
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    environmentBarrier.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    environmentBarrier.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
    environmentBarrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
    environmentBarrier.dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
    environmentBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    environmentBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    environmentBarrier.buffer = environmentBuffer_;
    environmentBarrier.offset = 0;
    environmentBarrier.size = VK_WHOLE_SIZE;
    VkDependencyInfo environmentDependency{
        VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    environmentDependency.bufferMemoryBarrierCount = 1;
    environmentDependency.pBufferMemoryBarriers = &environmentBarrier;
    vkCmdPipelineBarrier2(commandBuffer_, &environmentDependency);

    VkImageMemoryBarrier2 imageBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    imageBarrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
    imageBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    imageBarrier.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    imageBarrier.oldLayout = imageLayouts_[imageIndex];
    imageBarrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    imageBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imageBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imageBarrier.image = images_[imageIndex];
    imageBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo imageDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    imageDependency.imageMemoryBarrierCount = 1;
    imageDependency.pImageMemoryBarriers = &imageBarrier;
    vkCmdPipelineBarrier2(commandBuffer_, &imageDependency);

    VkImageMemoryBarrier2 depthBarrier{
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    depthBarrier.srcStageMask =
        depthInitialized_ ? VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
                          : VK_PIPELINE_STAGE_2_NONE;
    depthBarrier.srcAccessMask =
        depthInitialized_ ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                          : VK_ACCESS_2_NONE;
    depthBarrier.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    depthBarrier.dstAccessMask =
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    depthBarrier.oldLayout = depthInitialized_
                                 ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL
                                 : VK_IMAGE_LAYOUT_UNDEFINED;
    depthBarrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depthBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    depthBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    depthBarrier.image = depthImage_;
    depthBarrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    VkDependencyInfo depthDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    depthDependency.imageMemoryBarrierCount = 1;
    depthDependency.pImageMemoryBarriers = &depthBarrier;
    vkCmdPipelineBarrier2(commandBuffer_, &depthDependency);

    VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    attachment.imageView = imageViews_[imageIndex];
    attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.clearValue.color = {{0.008F, 0.016F, 0.035F, 1.0F}};
    VkRenderingAttachmentInfo depthAttachment{
        VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depthAttachment.imageView = depthView_;
    depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depthAttachment.clearValue.depthStencil = {1.0F, 0};
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, extent_};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &attachment;
    rendering.pDepthAttachment = &depthAttachment;
    vkCmdBeginRendering(commandBuffer_, &rendering);
    VkViewport viewport{0.0F, 0.0F, static_cast<float>(extent_.width),
                        static_cast<float>(extent_.height), 0.0F, 1.0F};
    VkRect2D scissor{{0, 0}, extent_};
    vkCmdSetViewport(commandBuffer_, 0, 1, &viewport);
    vkCmdSetScissor(commandBuffer_, 0, 1, &scissor);
    const std::array<float, 4> camera{
        0.65F, 0.42F,
        static_cast<float>(extent_.width) / static_cast<float>(extent_.height),
        largePointsSupported_ ? maxPointSize_ : 1.0F};
    vkCmdPushConstants(commandBuffer_, pipelineLayout_,
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(camera),
                       camera.data());
    vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      environmentPipeline_);
    const VkDeviceSize environmentOffset = 0;
    vkCmdBindVertexBuffers(commandBuffer_, 0, 1, &environmentBuffer_,
                           &environmentOffset);
    vkCmdDraw(commandBuffer_, environmentVertexCount_, 1, 0, 0);
    writeTimestamp(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 16);

    if (renderMode_ == RenderMode::Surface) {
      vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS,
                        surfacePipeline_);
      vkCmdBindDescriptorSets(commandBuffer_,
                              VK_PIPELINE_BIND_POINT_GRAPHICS,
                              pipelineLayout_, 0, 1, &particleSet_, 0,
                              nullptr);
      vkCmdDrawIndirect(commandBuffer_, surfaceDrawCommandBuffer_, 0, 1,
                        sizeof(VkDrawIndirectCommand));
    } else {
      vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS,
                        pipeline_);
      vkCmdBindDescriptorSets(commandBuffer_,
                              VK_PIPELINE_BIND_POINT_GRAPHICS,
                              pipelineLayout_, 0, 1, &particleSet_, 0,
                              nullptr);
      vkCmdDraw(commandBuffer_, static_cast<uint32_t>(particleCount_), 1, 0,
                0);
    }
    writeTimestamp(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 17);
    // The ImGui panel is drawn after the timed passes, inside the same
    // dynamic-rendering scope; benchmark modes never set an overlay.
    if (overlay_) overlay_(commandBuffer_);
    vkCmdEndRendering(commandBuffer_);
    depthInitialized_ = true;

    imageBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    imageBarrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    imageBarrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
    imageBarrier.dstAccessMask = VK_ACCESS_2_NONE;
    imageBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    imageBarrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier2(commandBuffer_, &imageDependency);
    imageLayouts_[imageIndex] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    }
    if (collectParticleMetrics_) {
      // Every buffer collectBenchmarkMetrics() reads through its mapping.
      constexpr uint32_t kHostReadBufferCount = 6;
      VkBufferMemoryBarrier2 hostBarriers[kHostReadBufferCount]{};
      const VkBuffer buffers[kHostReadBufferCount] = {
          particleBuffer_, countBuffer_, cellTypeBuffer_,
          gridWeightBuffer_, gridBuffer_, divergenceBuffer_};
      for (uint32_t index = 0; index < kHostReadBufferCount; ++index) {
        hostBarriers[index] = {
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        hostBarriers[index].srcStageMask =
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        hostBarriers[index].srcAccessMask =
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        hostBarriers[index].dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        hostBarriers[index].dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        hostBarriers[index].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hostBarriers[index].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hostBarriers[index].buffer = buffers[index];
        hostBarriers[index].offset = 0;
        hostBarriers[index].size = VK_WHOLE_SIZE;
      }
      VkDependencyInfo hostDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      hostDependency.bufferMemoryBarrierCount = kHostReadBufferCount;
      hostDependency.pBufferMemoryBarriers = hostBarriers;
      vkCmdPipelineBarrier2(commandBuffer_, &hostDependency);
    }
    if (profilingEnabled_) {
      writeTimestamp(VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                     renderEnabled_ ? 18 : 12);
    }
    checkVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");

    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    command.commandBuffer = commandBuffer_;
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    if (renderEnabled_) {
      wait.semaphore = imageAvailable_;
      wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      signal.semaphore = renderFinished_[imageIndex];
      signal.stageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
      submit.waitSemaphoreInfoCount = 1;
      submit.pWaitSemaphoreInfos = &wait;
    }
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &command;
    if (renderEnabled_) {
      submit.signalSemaphoreInfoCount = 1;
      submit.pSignalSemaphoreInfos = &signal;
    }
    checkVk(vkQueueSubmit2(queue_, 1, &submit, frameFence_), "vkQueueSubmit2");
    if (renderEnabled_) {
      VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
      present.waitSemaphoreCount = 1;
      present.pWaitSemaphores = &renderFinished_[imageIndex];
      present.swapchainCount = 1;
      present.pSwapchains = &swapchain_;
      present.pImageIndices = &imageIndex;
      VkResult result = vkQueuePresentKHR(queue_, &present);
      if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR &&
          result != VK_ERROR_OUT_OF_DATE_KHR) {
        checkVk(result, "vkQueuePresentKHR");
      }
    }
    return true;
  }

  struct BenchmarkMetrics {
    float maxSpeed = 0.0F;
    std::array<float, 3> minPosition{};
    std::array<float, 3> maxPosition{};
    std::array<double, 3> meanPosition{};
    double estimatedFluidVolume = 0.0;
    double uncappedFluidVolume = 0.0;
    double gridMassVolume = 0.0;
    double occupancyClippingLossPercent = 0.0;
    uint64_t gridDepositedParticleCount = 0;
    int64_t gridDepositParticleDelta = 0;
    uint64_t fluidCellParticleCount = 0;
    uint32_t saturatedFluidCellCount = 0;
    uint32_t particlesInsideObstacles = 0;
    double phaseFieldVolume = 0.0;
    double preProjectionDivergenceRms = 0.0;
    double postProjectionDivergenceRms = 0.0;
    double divergenceReductionPercent = 0.0;
    double gpuFrameTimeMs = 0.0;
    std::array<double, kGpuPassTimingCount> gpuPassTimesMs{};
    std::array<double, kGpuPassGroupCount> gpuPassGroupTimesMs{};
    std::array<uint32_t, kDensitySliceCount> verticalSliceParticleCounts{};
  };

  struct GpuTimings {
    double frameTimeMs = 0.0;
    std::array<double, kGpuPassTimingCount> passTimesMs{};
    std::array<double, kGpuPassGroupCount> groupTimesMs{};
  };

  uint32_t gridCellCount() const { return gridCellCount_; }

  // Particle-density fluid volume (fluid_volume.h) of the particles as they
  // are after the last completed step. Call after collectBenchmarkMetrics(),
  // which waits for the frame fence.
  FluidVolumeEstimator::Result measureFluidVolume(
      FluidVolumeEstimator &estimator) const {
    const auto *particles = static_cast<const Particle *>(mappedParticles_);
    return estimator.measure(particleCount_, [particles](size_t index) {
      return particles[index].position;
    });
  }
  // Mean kinetic and potential energy per unit mass (J/kg) of the particles
  // after the last completed step; equal-mass particles, potential measured
  // from the floor (the top of the one-cell wall). Same timing rule as
  // measureFluidVolume().
  struct ParticleEnergy {
    double kinetic = 0.0;
    double potential = 0.0;
  };
  ParticleEnergy measureParticleEnergy() const {
    const auto *particles = static_cast<const Particle *>(mappedParticles_);
    const double floorY = 1.0 / static_cast<double>(gridResolution_);
    double kinetic = 0.0;
    double potential = 0.0;
    for (size_t i = 0; i < particleCount_; ++i) {
      const auto &v = particles[i].velocity;
      kinetic += 0.5 * (static_cast<double>(v[0]) * v[0] +
                        static_cast<double>(v[1]) * v[1] +
                        static_cast<double>(v[2]) * v[2]);
      potential += kGravity * (particles[i].position[1] - floorY);
    }
    const double count = static_cast<double>(particleCount_);
    return {kinetic / count, potential / count};
  }
  uint32_t gridResolution() const { return gridResolution_; }
  uint32_t pressureIterations() const { return pressureIterations_; }
  VkExtent2D swapchainExtent() const { return extent_; }
  const std::string &deviceName() const { return deviceName_; }

  // One CSV comment field list describing GPU memory use, split into the
  // device-local heap (VRAM) and the other heaps (system memory the GPU
  // reads over PCIe). app_* counts this renderer's own vkAllocateMemory
  // calls; budget_* is VK_EXT_memory_budget's per-process heap usage, which
  // also covers driver-owned memory such as swapchain images.
  std::string memoryReport(const char *prefix) const {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 memory{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    memory.pNext = memoryBudgetSupported_ ? &budget : nullptr;
    vkGetPhysicalDeviceMemoryProperties2(physical_, &memory);
    VkDeviceSize appLocal = 0;
    VkDeviceSize appHost = 0;
    VkDeviceSize usageLocal = 0;
    VkDeviceSize usageHost = 0;
    VkDeviceSize budgetLocal = 0;
    VkDeviceSize heapLocal = 0;
    const auto &properties = memory.memoryProperties;
    for (uint32_t heap = 0; heap < properties.memoryHeapCount; ++heap) {
      const bool local = (properties.memoryHeaps[heap].flags &
                          VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
      (local ? appLocal : appHost) += allocatedHeapBytes_[heap];
      (local ? usageLocal : usageHost) += budget.heapUsage[heap];
      if (local) {
        budgetLocal += budget.heapBudget[heap];
        heapLocal += properties.memoryHeaps[heap].size;
      }
    }
    std::ostringstream out;
    out << prefix << "app_device_local_bytes=" << appLocal << ','
        << prefix << "app_host_visible_bytes=" << appHost << ','
        << prefix << "app_allocation_count=" << allocations_.size() << ',';
    if (memoryBudgetSupported_) {
      out << prefix << "budget_device_local_usage_bytes=" << usageLocal
          << ',' << prefix << "budget_host_usage_bytes=" << usageHost << ','
          << prefix << "budget_device_local_budget_bytes=" << budgetLocal;
    } else {
      out << prefix << "budget_device_local_usage_bytes=NA," << prefix
          << "budget_host_usage_bytes=NA," << prefix
          << "budget_device_local_budget_bytes=NA";
    }
    out << ',' << prefix << "device_local_heap_bytes=" << heapLocal << ','
        << prefix << "allocations=";
    for (size_t i = 0; i < allocations_.size(); ++i) {
      out << (i ? ";" : "") << 'h' << allocations_[i].first << ':'
          << allocations_[i].second;
    }
    return out.str();
  }
  SimulationMethod method() const { return method_; }
  bool damBreakScene() const { return damBreakScene_; }
  float lastDt() const { return lastDt_; }
  uint32_t frameCount() const {
    return static_cast<const SimulationParameters *>(mappedParameters_)
        ->frameCount;
  }

  // Interactive preview: false passes dt straight through (CFL-driven step),
  // true clamps it to the real-time range [1/500, 1/30] s.
  void setClampDt(bool clamp) { clampDt_ = clamp; }

  bool densityCorrection() const { return densityCorrection_; }
  // Takes effect from the next step; no reset needed.
  void setDensityCorrection(bool enabled) {
    densityCorrection_ = enabled;
    static_cast<SimulationParameters *>(mappedParameters_)->flags =
        enabled ? 1U : 0U;
  }

  // Records extra draw commands inside the frame's dynamic-rendering scope.
  void setOverlay(std::function<void(VkCommandBuffer)> overlay) {
    overlay_ = std::move(overlay);
  }

  void waitIdle() const {
    if (device_) vkDeviceWaitIdle(device_);
  }

  // Largest particle speed after the last submitted step. Waits for that
  // step; needs collectParticleMetrics so the step ends with a host barrier.
  float maxParticleSpeed() const {
    checkVk(vkWaitForFences(device_, 1, &frameFence_, VK_TRUE, UINT64_MAX),
            "vkWaitForFences");
    const auto *particles = static_cast<const Particle *>(mappedParticles_);
    float maxSpeedSquared = 0.0F;
    for (size_t index = 0; index < particleCount_; ++index) {
      const auto &v = particles[index].velocity;
      const float speedSquared = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      if (std::isfinite(speedSquared)) {
        maxSpeedSquared = std::max(maxSpeedSquared, speedSquared);
      }
    }
    return std::sqrt(maxSpeedSquared);
  }

  // Restarts the simulation with a new method and scene without recreating
  // any Vulkan object: refills the particles, rewinds the parameter block and
  // zeroes the host-visible grid state. Every other grid buffer is rebuilt
  // from the particles by the first passes of the next step.
  void resetSimulation(SimulationMethod method, bool damBreakScene) {
    waitIdle();
    method_ = method;
    damBreakScene_ = damBreakScene;
    previousDt_ = 0.01F;
    lastDt_ = 0.0F;
    initializeParticles();
    writeInitialParameters();
    const VkDeviceSize gridBytes = static_cast<VkDeviceSize>(gridCellCount_) * 16U;
    const VkDeviceSize scalarBytes =
        static_cast<VkDeviceSize>(gridCellCount_) * sizeof(uint32_t);
    std::memset(mappedGrid_, 0, gridBytes);
    std::memset(mappedPreForceGrid_, 0, gridBytes);
    std::memset(mappedGridWeights_, 0, gridBytes);
    std::memset(mappedCounts_, 0, scalarBytes);
    std::memset(mappedCellTypes_, 0, scalarBytes);
    std::memset(mappedPressureA_, 0, scalarBytes);
    std::memset(mappedPressureB_, 0, scalarBytes);
    std::memset(mappedDivergence_, 0, scalarBytes);
  }

  // What ImGui_ImplVulkan_Init needs from this renderer.
  struct OverlayTarget {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    uint32_t queueFamily;
    VkQueue queue;
    uint32_t minImageCount;
    uint32_t imageCount;
    VkFormat colorFormat;
    VkFormat depthFormat;
  };
  OverlayTarget overlayTarget() const {
    const auto imageCount = static_cast<uint32_t>(images_.size());
    return {instance_,    physical_,
            device_,      queueFamily_,
            queue_,       std::max(2U, minImageCount_),
            std::max(2U, imageCount), surfaceFormat_,
            depthFormat_};
  }

  GpuTimings collectGpuTimings() const {
    if (!profilingEnabled_) {
      throw std::runtime_error("GPU profiling was not enabled.");
    }
    checkVk(vkWaitForFences(device_, 1, &frameFence_, VK_TRUE, UINT64_MAX),
            "vkWaitForFences");
    std::array<uint64_t, kGpuTimestampQueryCount> timestamps{};
    const uint32_t queryCount = renderEnabled_
                                    ? kGpuTimestampQueryCount
                                    : kComputeTimestampQueryCount;
    checkVk(vkGetQueryPoolResults(device_, timestampQueryPool_, 0, queryCount,
                                  sizeof(timestamps), timestamps.data(),
                                  sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT |
                                      VK_QUERY_RESULT_WAIT_BIT),
            "vkGetQueryPoolResults");
    const auto elapsedMilliseconds = [&](uint32_t start, uint32_t end) {
      uint64_t delta = timestamps[end] - timestamps[start];
      if (timestampValidBits_ < 64U) {
        delta &= (uint64_t{1} << timestampValidBits_) - 1U;
      }
      return static_cast<double>(delta) * timestampPeriodNs_ / 1.0e6;
    };

    GpuTimings timings;
    const uint32_t passCount = renderEnabled_ ? 17U : 11U;
    for (uint32_t pass = 0; pass < passCount; ++pass) {
      timings.passTimesMs[pass] = elapsedMilliseconds(pass, pass + 1U);
    }
    timings.frameTimeMs =
        elapsedMilliseconds(0, queryCount - 1U);
    timings.passTimesMs[kGpuFrameTimingIndex] = timings.frameTimeMs;
    timings.groupTimesMs = groupGpuPassTimes(timings.passTimesMs);
    return timings;
  }

  BenchmarkMetrics collectBenchmarkMetrics() const {
    const GpuTimings timings = collectGpuTimings();
    const auto *particles = static_cast<const Particle *>(mappedParticles_);
    const auto *gridCounts = static_cast<const uint32_t *>(mappedCounts_);
    const auto *cellTypes = static_cast<const uint32_t *>(mappedCellTypes_);
    const auto *gridVelocities = static_cast<const float *>(mappedGrid_);
    const auto *gridWeights = static_cast<const float *>(mappedGridWeights_);
    const auto *divergence = static_cast<const float *>(mappedDivergence_);
    const double cellVolume =
        std::pow(static_cast<double>(gridSpacing_), 3.0);
    const double restParticlesPerCell =
        static_cast<double>(particleCount_) * cellVolume /
        kAnalyticInitialFluidVolume;
    BenchmarkMetrics metrics;
    metrics.minPosition.fill(std::numeric_limits<float>::infinity());
    metrics.maxPosition.fill(-std::numeric_limits<float>::infinity());
    std::array<double, 3> positionSum{};
    double preProjectionDivergenceSquaredSum = 0.0;
    double postProjectionDivergenceSquaredSum = 0.0;
    uint32_t fluidCellCount = 0;
    metrics.gpuFrameTimeMs = timings.frameTimeMs;
    metrics.gpuPassTimesMs = timings.passTimesMs;
    metrics.gpuPassGroupTimesMs = timings.groupTimesMs;
    for (size_t index = 0; index < particleCount_; ++index) {
      const Particle &particle = particles[index];
      const float x = particle.position[0];
      const float y = particle.position[1];
      const float z = particle.position[2];
      const float vx = particle.velocity[0];
      const float vy = particle.velocity[1];
      const float vz = particle.velocity[2];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
          !std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
        throw std::runtime_error(
            "Dam-break benchmark produced a non-finite particle state.");
      }
      if (insideSceneObstacle(x, y, z)) {
        ++metrics.particlesInsideObstacles;
      }
      const size_t slice = std::min(
          static_cast<size_t>(std::max(y, 0.0F) *
                              static_cast<float>(kDensitySliceCount)),
          kDensitySliceCount - 1U);
      ++metrics.verticalSliceParticleCounts[slice];

      const float speedSquared = vx * vx + vy * vy + vz * vz;
      metrics.maxSpeed = std::max(metrics.maxSpeed, std::sqrt(speedSquared));
      for (size_t axis = 0; axis < 3; ++axis) {
        metrics.minPosition[axis] =
            std::min(metrics.minPosition[axis], particle.position[axis]);
        metrics.maxPosition[axis] =
            std::max(metrics.maxPosition[axis], particle.position[axis]);
        positionSum[axis] += particle.position[axis];
      }
    }
    for (size_t axis = 0; axis < 3; ++axis) {
      metrics.meanPosition[axis] =
          positionSum[axis] / static_cast<double>(particleCount_);
    }

    const uint32_t resolution = gridResolution_;
    const auto inBounds = [resolution](int x, int y, int z) {
      return x >= 0 && y >= 0 && z >= 0 &&
             x < static_cast<int>(resolution) &&
             y < static_cast<int>(resolution) &&
             z < static_cast<int>(resolution);
    };
    const auto flatten = [resolution](int x, int y, int z) {
      return static_cast<uint32_t>(x) +
             static_cast<uint32_t>(y) * resolution +
             static_cast<uint32_t>(z) * resolution * resolution;
    };
    const auto componentVelocity =
        [&](int x, int y, int z, int axis) -> double {
      int neighborX = x;
      int neighborY = y;
      int neighborZ = z;
      if (axis == 0) ++neighborX;
      if (axis == 1) ++neighborY;
      if (axis == 2) ++neighborZ;
      if (!inBounds(x, y, z) ||
          !inBounds(neighborX, neighborY, neighborZ)) {
        return 0.0;
      }
      const uint32_t cellIndex = flatten(x, y, z);
      const uint32_t neighborIndex =
          flatten(neighborX, neighborY, neighborZ);
      const uint32_t cellType = cellTypes[cellIndex];
      const uint32_t neighborType = cellTypes[neighborIndex];
      if (cellType == 2U || neighborType == 2U ||
          (cellType == 0U && neighborType == 0U)) {
        return 0.0;
      }
      return gridVelocities[cellIndex * 4U +
                            static_cast<uint32_t>(axis)];
    };
    const double inverseGridSpacing = 1.0 / gridSpacing_;
    for (uint32_t index = 0; index < gridCellCount_; ++index) {
      if (cellTypes[index] != 1U) continue;
      const uint32_t x = index % resolution;
      const uint32_t y = (index / resolution) % resolution;
      const uint32_t z = index / (resolution * resolution);
      const double before = divergence[index];
      const double after =
          (componentVelocity(static_cast<int>(x), static_cast<int>(y),
                             static_cast<int>(z), 0) -
           componentVelocity(static_cast<int>(x) - 1, static_cast<int>(y),
                             static_cast<int>(z), 0) +
           componentVelocity(static_cast<int>(x), static_cast<int>(y),
                             static_cast<int>(z), 1) -
           componentVelocity(static_cast<int>(x), static_cast<int>(y) - 1,
                             static_cast<int>(z), 1) +
           componentVelocity(static_cast<int>(x), static_cast<int>(y),
                             static_cast<int>(z), 2) -
           componentVelocity(static_cast<int>(x), static_cast<int>(y),
                             static_cast<int>(z) - 1, 2)) *
          inverseGridSpacing;
      if (!std::isfinite(before) || !std::isfinite(after)) {
        throw std::runtime_error(
            "Dam-break benchmark produced non-finite grid divergence.");
      }
      preProjectionDivergenceSquaredSum += before * before;
      postProjectionDivergenceSquaredSum += after * after;
      ++fluidCellCount;
    }
    if (fluidCellCount > 0U) {
      const double inverseFluidCellCount =
          1.0 / static_cast<double>(fluidCellCount);
      metrics.preProjectionDivergenceRms =
          std::sqrt(preProjectionDivergenceSquaredSum *
                    inverseFluidCellCount);
      metrics.postProjectionDivergenceRms =
          std::sqrt(postProjectionDivergenceSquaredSum *
                    inverseFluidCellCount);
      if (metrics.preProjectionDivergenceRms >
          std::numeric_limits<double>::epsilon()) {
        metrics.divergenceReductionPercent =
            100.0 * (1.0 - metrics.postProjectionDivergenceRms /
                              metrics.preProjectionDivergenceRms);
      }
    }

    const double volumePerGridParticle =
        cellVolume / restParticlesPerCell;
    for (uint32_t index = 0; index < gridCellCount_; ++index) {
      const uint32_t cellParticleCount = gridCounts[index];
      metrics.gridDepositedParticleCount += cellParticleCount;
      metrics.gridMassVolume +=
          static_cast<double>(cellParticleCount) * volumePerGridParticle;
      if ((static_cast<uint32_t>(method_) & 4U) != 0U &&
          cellTypes[index] != 2U) {
        metrics.phaseFieldVolume +=
            static_cast<double>(gridWeights[index * 4U + 3U]) * cellVolume;
      }
      if (cellTypes[index] != 1U || cellParticleCount == 0U) {
        continue;
      }
      metrics.fluidCellParticleCount += cellParticleCount;
      const double uncappedCellVolume =
          static_cast<double>(cellParticleCount) * volumePerGridParticle;
      metrics.uncappedFluidVolume += uncappedCellVolume;
      if (uncappedCellVolume >= cellVolume) {
        ++metrics.saturatedFluidCellCount;
      }
      metrics.estimatedFluidVolume +=
          std::min(uncappedCellVolume, cellVolume);
    }
    metrics.gridDepositParticleDelta =
        static_cast<int64_t>(metrics.gridDepositedParticleCount) -
        static_cast<int64_t>(particleCount_);
    if (metrics.uncappedFluidVolume >
        std::numeric_limits<double>::epsilon()) {
      metrics.occupancyClippingLossPercent =
          100.0 * (metrics.uncappedFluidVolume -
                   metrics.estimatedFluidVolume) /
          metrics.uncappedFluidVolume;
    }
    return metrics;
  }

private:
  void writeTimestamp(VkPipelineStageFlags2 stage, uint32_t query) {
    if (profilingEnabled_) {
      vkCmdWriteTimestamp2(commandBuffer_, stage, timestampQueryPool_, query);
    }
  }

  void trackAllocation(const VkMemoryAllocateInfo &allocation) {
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical_, &memory);
    const uint32_t heap =
        memory.memoryTypes[allocation.memoryTypeIndex].heapIndex;
    allocatedHeapBytes_[heap] += allocation.allocationSize;
    allocations_.emplace_back(heap, allocation.allocationSize);
  }

  uint32_t findMemoryType(uint32_t allowed, VkMemoryPropertyFlags required) {
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical_, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
      if ((allowed & (1U << i)) &&
          (memory.memoryTypes[i].propertyFlags & required) == required) return i;
    throw std::runtime_error("No compatible Vulkan memory type.");
  }

  void createInstanceAndSurface() {
    std::vector<const char *> extensions;
    if (renderEnabled_) {
      extensions.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
      extensions.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
    }
    uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> availableLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());
    const char *validationLayer = "VK_LAYER_KHRONOS_validation";
    const bool validationAvailable = validationEnabled_ && std::any_of(
        availableLayers.begin(), availableLayers.end(), [&](const auto &layer) {
          return std::strcmp(layer.layerName, validationLayer) == 0;
        });
    std::vector<const char *> layers;
    VkDebugUtilsMessengerCreateInfoEXT debugInfo{
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    if (validationAvailable) {
      layers.push_back(validationLayer);
      extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
      debugInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
      debugInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
      debugInfo.pfnUserCallback = validationCallback;
      debugInfo.pUserData = validationStats_;
    } else if (validationEnabled_) {
      std::cerr << "Vulkan validation requested but " << validationLayer
                << " is not installed; validation counts will be NA.\n";
    }
    if (validationStats_ != nullptr) {
      validationStats_->setState(
          validationAvailable ? ValidationStats::State::Active
          : validationEnabled_ ? ValidationStats::State::LayerMissing
                               : ValidationStats::State::Off);
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "CG Particle Preview";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &app;
    info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    info.enabledLayerCount = static_cast<uint32_t>(layers.size());
    info.ppEnabledLayerNames = layers.data();
    info.pNext = validationAvailable ? &debugInfo : nullptr;
    checkVk(vkCreateInstance(&info, nullptr, &instance_), "vkCreateInstance");
    if (validationAvailable) {
      const auto createMessenger =
          reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
              vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
      if (createMessenger)
        checkVk(createMessenger(instance_, &debugInfo, nullptr, &debugMessenger_),
                "vkCreateDebugUtilsMessengerEXT");
    }
    if (renderEnabled_) {
      VkWin32SurfaceCreateInfoKHR surfaceInfo{
          VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
      surfaceInfo.hinstance = GetModuleHandleW(nullptr);
      surfaceInfo.hwnd = window_;
      checkVk(vkCreateWin32SurfaceKHR(instance_, &surfaceInfo, nullptr,
                                      &surface_),
              "vkCreateWin32SurfaceKHR");
    }
  }

  // Picks the best compatible GPU: discrete before integrated, so laptops with
  // hybrid graphics use the dedicated GPU. CG_GPU=<name substring> overrides.
  void selectDevice() {
    char gpuOverride[256] = {};
    const DWORD overrideLength =
        GetEnvironmentVariableA("CG_GPU", gpuOverride, sizeof(gpuOverride));
    std::string gpuFilter =
        overrideLength > 0 && overrideLength < sizeof(gpuOverride) ? gpuOverride : "";
    std::transform(gpuFilter.begin(), gpuFilter.end(), gpuFilter.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    int bestScore = -1;
    uint32_t count = 0;
    checkVk(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(count);
    checkVk(vkEnumeratePhysicalDevices(instance_, &count, devices.data()), "vkEnumeratePhysicalDevices");
    for (VkPhysicalDevice device : devices) {
      VkPhysicalDeviceProperties deviceProperties{};
      vkGetPhysicalDeviceProperties(device, &deviceProperties);
      if (deviceProperties.apiVersion < VK_API_VERSION_1_3) {
        continue;
      }
      std::string lowerName = deviceProperties.deviceName;
      std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (!gpuFilter.empty() && lowerName.find(gpuFilter) == std::string::npos) {
        continue;
      }
      const int score =
          deviceProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 3
          : deviceProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2
          : deviceProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU    ? 1
                                                                                  : 0;
      if (score <= bestScore) {
        continue;
      }
      uint32_t families = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(device, &families, nullptr);
      std::vector<VkQueueFamilyProperties> properties(families);
      vkGetPhysicalDeviceQueueFamilyProperties(device, &families, properties.data());
      for (uint32_t i = 0; i < families; ++i) {
        VkBool32 canPresent = VK_TRUE;
        if (renderEnabled_) {
          canPresent = VK_FALSE;
          checkVk(vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface_,
                                                       &canPresent),
                  "vkGetPhysicalDeviceSurfaceSupportKHR");
        }
        VkQueueFlags required = VK_QUEUE_COMPUTE_BIT;
        if (renderEnabled_) {
          required |= VK_QUEUE_GRAPHICS_BIT;
        }
        if ((properties[i].queueFlags & required) == required && canPresent) {
          if (properties[i].timestampValidBits == 0) {
            continue;
          }
          uint32_t extensionCount=0;
          vkEnumerateDeviceExtensionProperties(device,nullptr,&extensionCount,nullptr);
          std::vector<VkExtensionProperties> extensions(extensionCount);
          vkEnumerateDeviceExtensionProperties(device,nullptr,&extensionCount,extensions.data());
          const bool floatAtomicExtension=std::any_of(extensions.begin(),extensions.end(),[](const auto &e){
            return std::strcmp(e.extensionName,VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)==0;});
          const bool requiresSurfaceAtomics =
              renderEnabled_ && renderMode_ == RenderMode::Surface;
          const bool swapchainExtension = !renderEnabled_ ||
              std::any_of(extensions.begin(), extensions.end(),
                          [](const auto &e) {
                            return std::strcmp(
                                       e.extensionName,
                                       VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0;
                          });
          VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
          VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
          f13.pNext=&atomic;
          VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
          f2.pNext = &f13;
          vkGetPhysicalDeviceFeatures2(device, &f2);
          const bool surfaceAtomicsSupported =
              floatAtomicExtension && atomic.shaderBufferFloat32AtomicAdd;
          if ((!renderEnabled_ || f13.dynamicRendering) &&
              f13.synchronization2 &&
              (!requiresSurfaceAtomics || surfaceAtomicsSupported) &&
              swapchainExtension) {
            physical_ = device;
            queueFamily_ = i;
            timestampValidBits_ = properties[i].timestampValidBits;
            timestampPeriodNs_ = deviceProperties.limits.timestampPeriod;
            largePointsSupported_ = f2.features.largePoints == VK_TRUE;
            maxPointSize_ = deviceProperties.limits.pointSizeRange[1];
            deviceName_ = deviceProperties.deviceName;
            memoryBudgetSupported_ = std::any_of(
                extensions.begin(), extensions.end(), [](const auto &e) {
                  return std::strcmp(e.extensionName,
                                     VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
                });
            bestScore = score;
            break;
          }
        }
      }
    }
    if (physical_ != VK_NULL_HANDLE) {
      std::cout << "Using GPU: " << deviceName_ << '\n';
      return;
    }
    throw std::runtime_error(
        "No compatible Vulkan 1.3 queue with timestamp and "
        "shaderBufferFloat32AtomicAdd support was found.");
  }

  void createDevice() {
    const float priority = 1.0F;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamily_;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    const bool requiresSurfaceAtomics =
        renderEnabled_ && renderMode_ == RenderMode::Surface;
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    atomic.shaderBufferFloat32AtomicAdd =
        requiresSurfaceAtomics ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVulkan13Features features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    features.pNext = requiresSurfaceAtomics ? &atomic : nullptr;
    features.dynamicRendering = renderEnabled_ ? VK_TRUE : VK_FALSE;
    features.synchronization2 = VK_TRUE;
    VkPhysicalDeviceFeatures coreFeatures{};
    coreFeatures.largePoints =
        renderMode_ == RenderMode::Particles && largePointsSupported_
            ? VK_TRUE
            : VK_FALSE;
    std::vector<const char *> extensions;
    if (requiresSurfaceAtomics) {
      extensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    }
    if (renderEnabled_) {
      extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }
    if (memoryBudgetSupported_) {
      extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    }
    VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    info.pNext = &features;
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queueInfo;
    info.pEnabledFeatures = &coreFeatures;
    info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    checkVk(vkCreateDevice(physical_, &info, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);
  }

  void createSwapchain() {
    VkSurfaceCapabilitiesKHR caps{};
    checkVk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps), "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    uint32_t count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &count, formats.data());
    if (formats.empty()) throw std::runtime_error("Surface has no color formats.");
    VkSurfaceFormatKHR chosen = formats.front();
    for (auto format : formats)
      if (format.format == VK_FORMAT_B8G8R8A8_UNORM) { chosen = format; break; }
    surfaceFormat_ = chosen.format;
    extent_ = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent : VkExtent2D{800, 600};
    minImageCount_ = caps.minImageCount;
    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount && imageCount > caps.maxImageCount) imageCount = caps.maxImageCount;
    VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = surface_;
    info.minImageCount = imageCount;
    info.imageFormat = chosen.format;
    info.imageColorSpace = chosen.colorSpace;
    info.imageExtent = extent_;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.preTransform = caps.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    info.clipped = VK_TRUE;
    checkVk(vkCreateSwapchainKHR(device_, &info, nullptr, &swapchain_), "vkCreateSwapchainKHR");
    vkGetSwapchainImagesKHR(device_, swapchain_, &imageCount, nullptr);
    images_.resize(imageCount);
    vkGetSwapchainImagesKHR(device_, swapchain_, &imageCount, images_.data());
    imageViews_.resize(imageCount);
    imageLayouts_.assign(imageCount, VK_IMAGE_LAYOUT_UNDEFINED);
    for (uint32_t i = 0; i < imageCount; ++i) {
      VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      view.image = images_[i];
      view.viewType = VK_IMAGE_VIEW_TYPE_2D;
      view.format = surfaceFormat_;
      view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      checkVk(vkCreateImageView(device_, &view, nullptr, &imageViews_[i]), "vkCreateImageView");
    }
    createDepthResources();
  }

  void createDepthResources() {
    VkFormatProperties formatProperties{};
    vkGetPhysicalDeviceFormatProperties(physical_, depthFormat_,
                                        &formatProperties);
    if ((formatProperties.optimalTilingFeatures &
         VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0) {
      throw std::runtime_error(
          "The selected device does not support D32 depth attachments.");
    }

    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = depthFormat_;
    imageInfo.extent = {extent_.width, extent_.height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    checkVk(vkCreateImage(device_, &imageInfo, nullptr, &depthImage_),
            "vkCreateImage(depth)");

    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device_, depthImage_, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex =
        findMemoryType(requirements.memoryTypeBits,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    checkVk(vkAllocateMemory(device_, &allocation, nullptr, &depthMemory_),
            "vkAllocateMemory(depth)");
    trackAllocation(allocation);
    checkVk(vkBindImageMemory(device_, depthImage_, depthMemory_, 0),
            "vkBindImageMemory(depth)");

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = depthImage_;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = depthFormat_;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    checkVk(vkCreateImageView(device_, &viewInfo, nullptr, &depthView_),
            "vkCreateImageView(depth)");
  }

  void createMappedBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                          VkBuffer &buffer, VkDeviceMemory &memory,
                          void **mapped) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    checkVk(vkCreateBuffer(device_, &info, nullptr, &buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device_, buffer, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = findMemoryType(requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    checkVk(vkAllocateMemory(device_, &allocation, nullptr, &memory), "vkAllocateMemory");
    trackAllocation(allocation);
    checkVk(vkBindBufferMemory(device_, buffer, memory, 0), "vkBindBufferMemory");
    checkVk(vkMapMemory(device_, memory, 0, VK_WHOLE_SIZE, 0, mapped), "vkMapMemory");
  }

  void createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                          VkBuffer &buffer, VkDeviceMemory &memory) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    checkVk(vkCreateBuffer(device_, &info, nullptr, &buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device_, buffer, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex =
        findMemoryType(requirements.memoryTypeBits,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    checkVk(vkAllocateMemory(device_, &allocation, nullptr, &memory),
            "vkAllocateMemory");
    trackAllocation(allocation);
    checkVk(vkBindBufferMemory(device_, buffer, memory, 0),
            "vkBindBufferMemory");
  }

  void createSimulationBuffers() {
    const uint32_t resolution = gridResolution_;
    constexpr uint32_t surfaceResolution = 40;
    constexpr uint32_t maxVerticesPerCube = 36;
    gridCellCount_ = resolution * resolution * resolution;
    surfaceCellCount_ =
        surfaceResolution * surfaceResolution * surfaceResolution;
    const uint32_t surfaceCubeResolution = surfaceResolution - 1U;
    surfaceCubeCount_ = surfaceCubeResolution * surfaceCubeResolution *
                        surfaceCubeResolution;
    surfaceVertexCapacity_ =
        static_cast<VkDeviceSize>(surfaceCubeCount_) * maxVerticesPerCube;
    const VkDeviceSize gridBytes = static_cast<VkDeviceSize>(gridCellCount_) * 16;
    const VkDeviceSize scalarBytes = static_cast<VkDeviceSize>(gridCellCount_) * sizeof(uint32_t);
    const VkDeviceSize gridWeightBytes =
        static_cast<VkDeviceSize>(gridCellCount_) * 16;
    createMappedBuffer(particleCount_ * sizeof(Particle), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       particleBuffer_, particleMemory_, &mappedParticles_);
    initializeParticles();
    createMappedBuffer(sizeof(SimulationParameters), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                       parameterBuffer_, parameterMemory_, &mappedParameters_);
    writeInitialParameters();
    createRemainingSimulationBuffers(gridBytes, scalarBytes, gridWeightBytes);
  }

  void writeInitialParameters() {
    const uint32_t resolution = gridResolution_;
    *static_cast<SimulationParameters *>(mappedParameters_) =
        {1.0F / 144.0F, kGravity, 1.0F / resolution,
         static_cast<int32_t>(resolution), static_cast<int32_t>(resolution),
         static_cast<int32_t>(resolution), 0U,
         static_cast<uint32_t>(particleCount_), previousDt_,
         static_cast<uint32_t>(method_), phaseReferenceMass_,
         densityCorrection_ ? 1U : 0U};
  }

  // Fills the particle buffer with the dam-break block or the random cube.
  // The fixed seed makes every reset start from the same state.
  void initializeParticles() {
    auto *particles = static_cast<Particle *>(mappedParticles_);
    std::mt19937 random(2110479U);
    if (damBreakScene_) {
      std::uniform_real_distribution<float> xPosition(0.12F, 0.42F);
      std::uniform_real_distribution<float> yPosition(0.12F, 0.68F);
      std::uniform_real_distribution<float> zPosition(0.12F, 0.88F);
      for (size_t i = 0; i < particleCount_; ++i) {
        Position3 position{};
        do {
          position = {xPosition(random), yPosition(random), zPosition(random)};
        } while (insideSceneObstacle(position[0], position[1], position[2]));
        particles[i] = {{position[0], position[1], position[2], 0.0F},
                        {0.0F, 0.0F, 0.0F, 0.0F}};
      }
    } else {
      std::uniform_real_distribution<float> position(0.18F, 0.82F);
      std::uniform_real_distribution<float> velocity(-0.12F, 0.12F);
      for (size_t i = 0; i < particleCount_; ++i) {
        Position3 particlePosition{};
        do {
          particlePosition = {
              position(random), position(random), position(random)};
        } while (insideSceneObstacle(particlePosition[0],
                                     particlePosition[1],
                                     particlePosition[2]));
        particles[i] = {{particlePosition[0], particlePosition[1],
                         particlePosition[2], 0.0F},
                        {velocity(random), velocity(random), velocity(random),
                         0.0F}};
      }
    }
  }

  void createRemainingSimulationBuffers(VkDeviceSize gridBytes,
                                        VkDeviceSize scalarBytes,
                                        VkDeviceSize gridWeightBytes) {
    createMappedBuffer(gridBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, gridBuffer_, gridMemory_, &mappedGrid_);
    createMappedBuffer(gridBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       preForceGridBuffer_, preForceGridMemory_,
                       &mappedPreForceGrid_);
    createMappedBuffer(gridWeightBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       gridWeightBuffer_, gridWeightMemory_,
                       &mappedGridWeights_);
    createDeviceBuffer(static_cast<VkDeviceSize>(gridCellCount_) *
                           sizeof(uint32_t),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cellHeadsBuffer_,
                       cellHeadsMemory_);
    createDeviceBuffer(static_cast<VkDeviceSize>(particleCount_) *
                           sizeof(uint32_t),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, particleNextBuffer_,
                       particleNextMemory_);
    createDeviceBuffer(static_cast<VkDeviceSize>(particleCount_) * 16U,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       p2gWeightSumsBuffer_, p2gWeightSumsMemory_);
    createMappedBuffer(scalarBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, countBuffer_, countMemory_, &mappedCounts_);
    createMappedBuffer(scalarBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cellTypeBuffer_, cellTypeMemory_, &mappedCellTypes_);
    createMappedBuffer(static_cast<VkDeviceSize>(gridCellCount_) * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       pressureABuffer_, pressureAMemory_, &mappedPressureA_);
    createMappedBuffer(static_cast<VkDeviceSize>(gridCellCount_) * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       pressureBBuffer_, pressureBMemory_, &mappedPressureB_);
    createMappedBuffer(static_cast<VkDeviceSize>(gridCellCount_) * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       divergenceBuffer_, divergenceMemory_, &mappedDivergence_);
    const VkDeviceSize surfaceDensityBytes =
        static_cast<VkDeviceSize>(surfaceCellCount_) * sizeof(float);
    const VkDeviceSize surfaceMeshBytes =
        surfaceVertexCapacity_ * sizeof(SurfaceVertex);
    createDeviceBuffer(surfaceDensityBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       surfaceDensityBuffer_, surfaceDensityMemory_);
    createDeviceBuffer(surfaceDensityBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       smoothedSurfaceDensityBuffer_,
                       smoothedSurfaceDensityMemory_);
    createDeviceBuffer(surfaceMeshBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       surfaceMeshBuffer_, surfaceMeshMemory_);
    createDeviceBuffer(sizeof(VkDrawIndirectCommand),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                       surfaceDrawCommandBuffer_,
                       surfaceDrawCommandMemory_);
  }

  void createEnvironmentBuffer() {
    using Position = std::array<float, 3>;
    using Color = std::array<float, 4>;
    std::vector<EnvironmentVertex> vertices;
    const auto addQuad = [&vertices](const std::array<Position, 4> &corners,
                                     Position normal, Color color) {
      constexpr uint32_t indices[] = {0, 1, 2, 0, 2, 3};
      for (uint32_t index : indices) {
        vertices.push_back({corners[index], normal, color});
      }
    };
    const auto addTriangle =
        [&vertices](Position a, Position b, Position c, Position normalA,
                    Position normalB, Position normalC, Color color) {
          vertices.push_back({a, normalA, color});
          vertices.push_back({b, normalB, color});
          vertices.push_back({c, normalC, color});
        };

    const Color floorColor{0.16F, 0.20F, 0.25F, 1.0F};
    const Color wallColor{0.075F, 0.11F, 0.16F, 1.0F};
    const Color cubeColor{0.92F, 0.34F, 0.12F, 1.0F};
    const Color coneColor{0.98F, 0.61F, 0.18F, 1.0F};
    addQuad({Position{0.0F, 0.0F, 0.0F}, Position{0.0F, 0.0F, 1.0F},
             Position{1.0F, 0.0F, 1.0F}, Position{1.0F, 0.0F, 0.0F}},
            {0.0F, 1.0F, 0.0F}, floorColor);
    addQuad({Position{0.0F, 0.0F, 0.0F}, Position{1.0F, 0.0F, 0.0F},
             Position{1.0F, 1.0F, 0.0F}, Position{0.0F, 1.0F, 0.0F}},
            {0.0F, 0.0F, 1.0F}, wallColor);
    addQuad({Position{0.0F, 0.0F, 1.0F}, Position{0.0F, 0.0F, 0.0F},
             Position{0.0F, 1.0F, 0.0F}, Position{0.0F, 1.0F, 1.0F}},
            {1.0F, 0.0F, 0.0F}, wallColor);

    const float x0 = kCubeMin[0];
    const float x1 = kCubeMax[0];
    const float y0 = kCubeMin[1];
    const float y1 = kCubeMax[1];
    const float z0 = kCubeMin[2];
    const float z1 = kCubeMax[2];
    addQuad({Position{x0, y0, z1}, Position{x1, y0, z1},
             Position{x1, y1, z1}, Position{x0, y1, z1}},
            {0.0F, 0.0F, 1.0F}, cubeColor);
    addQuad({Position{x1, y0, z0}, Position{x0, y0, z0},
             Position{x0, y1, z0}, Position{x1, y1, z0}},
            {0.0F, 0.0F, -1.0F}, cubeColor);
    addQuad({Position{x1, y0, z1}, Position{x1, y0, z0},
             Position{x1, y1, z0}, Position{x1, y1, z1}},
            {1.0F, 0.0F, 0.0F}, cubeColor);
    addQuad({Position{x0, y0, z0}, Position{x0, y0, z1},
             Position{x0, y1, z1}, Position{x0, y1, z0}},
            {-1.0F, 0.0F, 0.0F}, cubeColor);
    addQuad({Position{x0, y1, z0}, Position{x0, y1, z1},
             Position{x1, y1, z1}, Position{x1, y1, z0}},
            {0.0F, 1.0F, 0.0F}, cubeColor);

    constexpr uint32_t coneSegments = 32;
    constexpr float twoPi = 6.28318530718F;
    const Position coneApex{kConeCenterX, kConeBaseY + kConeHeight,
                             kConeCenterZ};
    const float slope = kConeRadius / kConeHeight;
    for (uint32_t segment = 0; segment < coneSegments; ++segment) {
      const float angle0 =
          twoPi * static_cast<float>(segment) /
          static_cast<float>(coneSegments);
      const float angle1 =
          twoPi * static_cast<float>(segment + 1U) /
          static_cast<float>(coneSegments);
      const float middleAngle = (angle0 + angle1) * 0.5F;
      const Position base0{
          kConeCenterX + kConeRadius * std::cos(angle0), kConeBaseY,
          kConeCenterZ + kConeRadius * std::sin(angle0)};
      const Position base1{
          kConeCenterX + kConeRadius * std::cos(angle1), kConeBaseY,
          kConeCenterZ + kConeRadius * std::sin(angle1)};
      const Position normal0{std::cos(angle0), slope, std::sin(angle0)};
      const Position normal1{std::cos(angle1), slope, std::sin(angle1)};
      const Position normalApex{
          std::cos(middleAngle), slope, std::sin(middleAngle)};
      addTriangle(base0, coneApex, base1, normal0, normalApex, normal1,
                  coneColor);
    }

    environmentVertexCount_ = static_cast<uint32_t>(vertices.size());
    createMappedBuffer(
        vertices.size() * sizeof(EnvironmentVertex),
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, environmentBuffer_,
        environmentMemory_, &mappedEnvironment_);
    std::memcpy(mappedEnvironment_, vertices.data(),
                vertices.size() * sizeof(EnvironmentVertex));
  }

  void createSimulationPipelines() {
    std::array<VkDescriptorSetLayoutBinding, 17> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = i == 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                           : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags =
          (i == 0 || i == 10)
              ? VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT
              : VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    setInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    setInfo.pBindings = bindings.data();
    checkVk(vkCreateDescriptorSetLayout(device_, &setInfo, nullptr, &descriptorLayout_), "vkCreateDescriptorSetLayout");
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &descriptorLayout_;
    VkPushConstantRange cameraRange{};
    cameraRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    cameraRange.offset = 0;
    cameraRange.size = sizeof(float) * 4U;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &cameraRange;
    checkVk(vkCreatePipelineLayout(device_, &layout, nullptr, &pipelineLayout_), "vkCreatePipelineLayout");
    computePipelineLayout_ = pipelineLayout_;

    std::array<VkDescriptorPoolSize, 2> poolSizes{{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2}}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 2;
    pool.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    pool.pPoolSizes = poolSizes.data();
    checkVk(vkCreateDescriptorPool(device_, &pool, nullptr, &descriptorPool_), "vkCreateDescriptorPool");
    VkDescriptorSetLayout setLayouts[] = {descriptorLayout_, descriptorLayout_};
    VkDescriptorSet sets[2]{};
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = descriptorPool_;
    alloc.descriptorSetCount = 2;
    alloc.pSetLayouts = setLayouts;
    checkVk(vkAllocateDescriptorSets(device_, &alloc, sets), "vkAllocateDescriptorSets");
    particleSet_ = sets[0];
    pressureSetB_ = sets[1];
    const VkDescriptorBufferInfo base[] = {
        {particleBuffer_,0,particleCount_*sizeof(Particle)}, {gridBuffer_,0,gridCellCount_*16},
        {parameterBuffer_,0,sizeof(SimulationParameters)}, {pressureABuffer_,0,gridCellCount_*4},
        {pressureBBuffer_,0,gridCellCount_*4}, {divergenceBuffer_,0,gridCellCount_*4},
        {cellTypeBuffer_,0,gridCellCount_*4}, {countBuffer_,0,gridCellCount_*4},
        {surfaceDensityBuffer_,0,surfaceCellCount_*sizeof(float)},
        {smoothedSurfaceDensityBuffer_,0,surfaceCellCount_*sizeof(float)},
        {surfaceMeshBuffer_,0,surfaceVertexCapacity_*sizeof(SurfaceVertex)},
        {surfaceDrawCommandBuffer_,0,sizeof(VkDrawIndirectCommand)},
        {preForceGridBuffer_,0,gridCellCount_*16},
        {gridWeightBuffer_,0,gridCellCount_*16},
        {cellHeadsBuffer_,0,gridCellCount_*sizeof(uint32_t)},
        {particleNextBuffer_,0,particleCount_*sizeof(uint32_t)},
        {p2gWeightSumsBuffer_,0,particleCount_*16}};
    const VkDescriptorBufferInfo alternate[] = {
        base[0],base[1],base[2],base[4],base[3],base[5],base[6],base[7],
        base[8],base[9],base[10],base[11],base[12],base[13],base[14],
        base[15],base[16]};
    for (uint32_t setIndex=0; setIndex<2; ++setIndex) {
      VkWriteDescriptorSet writes[17]{};
      for (uint32_t i=0;i<17;++i) {
        writes[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; writes[i].dstSet=sets[setIndex];
        writes[i].dstBinding=i; writes[i].descriptorCount=1;
        writes[i].descriptorType=i==2?VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo=setIndex?&alternate[i]:&base[i];
      }
      vkUpdateDescriptorSets(device_,17,writes,0,nullptr);
    }
    const char *names[] = {"grid_clear.comp","p2g_bin.comp","p2g.comp",
      "grid_normalize.comp","divergence.comp","pressure_clear.comp",
      "pressure_jacobi.comp","velocity_projection.comp","g2p.comp",
      "advection.comp","surface_clear.comp","surface_splat.comp",
      "surface_blur.comp","marching_cubes.comp"};
    const size_t namedPipelineCount =
        renderEnabled_ && renderMode_ == RenderMode::Surface ? 14U : 10U;
    // Velocity extrapolation passes always follow the named passes.
    // Then the three density-correction passes.
    const char *extrapolationNames[] = {"velocity_extrapolate_layer1.comp",
                                        "velocity_extrapolate_layer2.comp",
                                        "density_rhs.comp",
                                        "density_jacobi.comp",
                                        "density_apply.comp"};
    extrapolationPipelineBase_ = namedPipelineCount;
    densityPipelineBase_ = namedPipelineCount + 2U;
    passPipelines_.resize(namedPipelineCount + 5U);
    for (size_t i=0;i<passPipelines_.size();++i) {
      const char *name = i < namedPipelineCount
                             ? names[i]
                             : extrapolationNames[i - namedPipelineCount];
      const std::string path=std::string(CG_SHADER_DIR)+"/"+name+".spv";
      VkShaderModule module=shaderModule(path.c_str());
      VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
      stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; stage.module=module; stage.pName="main";
      VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      info.stage=stage; info.layout=computePipelineLayout_;
      VkResult result=vkCreateComputePipelines(device_,VK_NULL_HANDLE,1,&info,nullptr,&passPipelines_[i]);
      vkDestroyShaderModule(device_,module,nullptr);
      checkVk(result,"vkCreateComputePipelines");
    }
  }

  // Density correction (position-only, both methods): over-density per
  // fluid cell -> Jacobi solve of -lap(q) = s in the pressure buffers ->
  // move particles by -grad(q). Runs after P2G so the cell counts are
  // current, and before the velocity divergence pass, which overwrites the
  // divergence buffer and clears the pressure buffers again.
  void recordDensityCorrection(uint32_t cellGroups, uint32_t particleGroups) {
    if (!densityCorrection_ || lastDt_ <= 0.0F) return;
    dispatchPass(commandBuffer_, passPipelines_[densityPipelineBase_],
                 particleSet_, cellGroups);
    // pressure_clear zeroes both q buffers.
    dispatchPass(commandBuffer_, passPipelines_[5], particleSet_, cellGroups);
    computeBarrier(commandBuffer_);
    for (uint32_t iteration = 0; iteration < kDensityCorrectionIterations;
         ++iteration) {
      const VkDescriptorSet set =
          (iteration & 1U) ? pressureSetB_ : particleSet_;
      dispatchPass(commandBuffer_, passPipelines_[densityPipelineBase_ + 1U],
                   set, cellGroups);
      computeBarrier(commandBuffer_);
    }
    const VkDescriptorSet finalQ =
        (kDensityCorrectionIterations & 1U) ? pressureSetB_ : particleSet_;
    dispatchPass(commandBuffer_, passPipelines_[densityPipelineBase_ + 2U],
                 finalQ, particleGroups);
    computeBarrier(commandBuffer_);
  }

  void dispatchPass(VkCommandBuffer cmd, VkPipeline pipeline, VkDescriptorSet set, uint32_t groups) {
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,computePipelineLayout_,0,1,&set,0,nullptr);
    vkCmdDispatch(cmd,groups,1,1);
  }

  void computeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask=VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask=VK_ACCESS_2_SHADER_STORAGE_READ_BIT|VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount=1; dependency.pMemoryBarriers=&barrier;
    vkCmdPipelineBarrier2(cmd,&dependency);
  }

  VkShaderModule shaderModule(const char *path) {
    const auto code = readSpirv(path);
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = code.size() * sizeof(uint32_t);
    info.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    checkVk(vkCreateShaderModule(device_, &info, nullptr, &module), "vkCreateShaderModule");
    return module;
  }

  void createPipeline() {
    VkShaderModule vertex = shaderModule(CG_POINT_VERTEX_SPV);
    VkShaderModule fragment = shaderModule(CG_POINT_FRAGMENT_SPV);
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex;
    stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment;
    stages[1].pName = "main";
    // The vertex shader fetches particles from the compute shader's SSBO.
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0F;
    VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depthState{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depthState.depthTestEnable = VK_TRUE;
    depthState.depthWriteEnable = VK_TRUE;
    depthState.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blending.attachmentCount = 1;
    blending.pAttachments = &blend;
    VkDynamicState dynamics[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamics;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &surfaceFormat_;
    rendering.depthAttachmentFormat = depthFormat_;
    VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline.pNext = &rendering;
    pipeline.stageCount = 2;
    pipeline.pStages = stages;
    pipeline.pVertexInputState = &input;
    pipeline.pInputAssemblyState = &assembly;
    pipeline.pViewportState = &viewport;
    pipeline.pRasterizationState = &raster;
    pipeline.pMultisampleState = &samples;
    pipeline.pDepthStencilState = &depthState;
    pipeline.pColorBlendState = &blending;
    pipeline.pDynamicState = &dynamic;
    pipeline.layout = pipelineLayout_;
    pipeline.renderPass = VK_NULL_HANDLE;
    checkVk(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &pipeline, nullptr, &pipeline_), "vkCreateGraphicsPipelines");
    vkDestroyShaderModule(device_, fragment, nullptr);
    vkDestroyShaderModule(device_, vertex, nullptr);
  }

  void createSurfacePipeline() {
    VkShaderModule vertex = shaderModule(CG_SURFACE_VERTEX_SPV);
    VkShaderModule fragment = shaderModule(CG_SURFACE_FRAGMENT_SPV);
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex;
    stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0F;
    VkPipelineMultisampleStateCreateInfo samples{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depthState{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depthState.depthTestEnable = VK_TRUE;
    depthState.depthWriteEnable = VK_TRUE;
    depthState.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blending{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blending.attachmentCount = 1;
    blending.pAttachments = &blend;
    VkDynamicState dynamics[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                 VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamics;
    VkPipelineRenderingCreateInfo rendering{
        VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &surfaceFormat_;
    rendering.depthAttachmentFormat = depthFormat_;
    VkGraphicsPipelineCreateInfo pipeline{
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline.pNext = &rendering;
    pipeline.stageCount = 2;
    pipeline.pStages = stages;
    pipeline.pVertexInputState = &input;
    pipeline.pInputAssemblyState = &assembly;
    pipeline.pViewportState = &viewport;
    pipeline.pRasterizationState = &raster;
    pipeline.pMultisampleState = &samples;
    pipeline.pDepthStencilState = &depthState;
    pipeline.pColorBlendState = &blending;
    pipeline.pDynamicState = &dynamic;
    pipeline.layout = pipelineLayout_;
    pipeline.renderPass = VK_NULL_HANDLE;
    VkResult result = vkCreateGraphicsPipelines(
        device_, VK_NULL_HANDLE, 1, &pipeline, nullptr, &surfacePipeline_);
    vkDestroyShaderModule(device_, fragment, nullptr);
    vkDestroyShaderModule(device_, vertex, nullptr);
    checkVk(result, "vkCreateGraphicsPipelines(surface)");
  }

  void createEnvironmentPipeline() {
    VkShaderModule vertex = shaderModule(CG_ENVIRONMENT_VERTEX_SPV);
    VkShaderModule fragment = shaderModule(CG_ENVIRONMENT_FRAGMENT_SPV);
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex;
    stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = sizeof(EnvironmentVertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription attributes[] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
         static_cast<uint32_t>(offsetof(EnvironmentVertex, position))},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
         static_cast<uint32_t>(offsetof(EnvironmentVertex, normal))},
        {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT,
         static_cast<uint32_t>(offsetof(EnvironmentVertex, color))}};
    VkPipelineVertexInputStateCreateInfo input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    input.vertexBindingDescriptionCount = 1;
    input.pVertexBindingDescriptions = &binding;
    input.vertexAttributeDescriptionCount =
        static_cast<uint32_t>(sizeof(attributes) / sizeof(attributes[0]));
    input.pVertexAttributeDescriptions = attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0F;
    VkPipelineMultisampleStateCreateInfo samples{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depthState{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depthState.depthTestEnable = VK_TRUE;
    depthState.depthWriteEnable = VK_TRUE;
    depthState.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blending{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blending.attachmentCount = 1;
    blending.pAttachments = &blend;
    VkDynamicState dynamics[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                 VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamics;
    VkPipelineRenderingCreateInfo rendering{
        VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &surfaceFormat_;
    rendering.depthAttachmentFormat = depthFormat_;
    VkGraphicsPipelineCreateInfo pipeline{
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline.pNext = &rendering;
    pipeline.stageCount = 2;
    pipeline.pStages = stages;
    pipeline.pVertexInputState = &input;
    pipeline.pInputAssemblyState = &assembly;
    pipeline.pViewportState = &viewport;
    pipeline.pRasterizationState = &raster;
    pipeline.pMultisampleState = &samples;
    pipeline.pDepthStencilState = &depthState;
    pipeline.pColorBlendState = &blending;
    pipeline.pDynamicState = &dynamic;
    pipeline.layout = pipelineLayout_;
    pipeline.renderPass = VK_NULL_HANDLE;
    VkResult result = vkCreateGraphicsPipelines(
        device_, VK_NULL_HANDLE, 1, &pipeline, nullptr,
        &environmentPipeline_);
    vkDestroyShaderModule(device_, fragment, nullptr);
    vkDestroyShaderModule(device_, vertex, nullptr);
    checkVk(result, "vkCreateGraphicsPipelines(environment)");
  }

  void createCommandsAndSync() {
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = queueFamily_;
    checkVk(vkCreateCommandPool(device_, &pool, nullptr, &commandPool_), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocation.commandPool = commandPool_;
    allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocation.commandBufferCount = 1;
    checkVk(vkAllocateCommandBuffers(device_, &allocation, &commandBuffer_), "vkAllocateCommandBuffers");
    if (renderEnabled_) {
      VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
      checkVk(vkCreateSemaphore(device_, &semaphore, nullptr, &imageAvailable_),
              "vkCreateSemaphore(imageAvailable)");
      renderFinished_.resize(images_.size());
      for (auto &finished : renderFinished_) {
        checkVk(vkCreateSemaphore(device_, &semaphore, nullptr, &finished),
                "vkCreateSemaphore(renderFinished)");
      }
    }
    VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    checkVk(vkCreateFence(device_, &fence, nullptr, &frameFence_), "vkCreateFence");
    VkQueryPoolCreateInfo queryPool{
        VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    queryPool.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryPool.queryCount = kGpuTimestampQueryCount;
    checkVk(vkCreateQueryPool(device_, &queryPool, nullptr,
                              &timestampQueryPool_),
            "vkCreateQueryPool");
  }

  void cleanup() noexcept {
    if (device_) vkDeviceWaitIdle(device_);
    if (device_ && frameFence_) vkDestroyFence(device_, frameFence_, nullptr);
    if (device_ && timestampQueryPool_)
      vkDestroyQueryPool(device_, timestampQueryPool_, nullptr);
    for (auto finished : renderFinished_)
      if (device_ && finished) vkDestroySemaphore(device_, finished, nullptr);
    if (device_ && imageAvailable_) vkDestroySemaphore(device_, imageAvailable_, nullptr);
    if (device_ && commandPool_) vkDestroyCommandPool(device_, commandPool_, nullptr);
    if (device_ && pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
    if (device_ && surfacePipeline_)
      vkDestroyPipeline(device_, surfacePipeline_, nullptr);
    if (device_ && environmentPipeline_)
      vkDestroyPipeline(device_, environmentPipeline_, nullptr);
    for (auto pass : passPipelines_) if (device_ && pass) vkDestroyPipeline(device_, pass, nullptr);
    if (device_ && descriptorPool_) vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
    if (device_ && pipelineLayout_) vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
    if (device_ && descriptorLayout_) vkDestroyDescriptorSetLayout(device_, descriptorLayout_, nullptr);
    if (device_ && mappedParticles_) vkUnmapMemory(device_, particleMemory_);
    if (device_ && mappedParameters_) vkUnmapMemory(device_, parameterMemory_);
    if (device_ && mappedGrid_) vkUnmapMemory(device_, gridMemory_);
    if (device_ && mappedPreForceGrid_)
      vkUnmapMemory(device_, preForceGridMemory_);
    if (device_ && mappedGridWeights_)
      vkUnmapMemory(device_, gridWeightMemory_);
    if (device_ && mappedCounts_) vkUnmapMemory(device_, countMemory_);
    if (device_ && mappedCellTypes_) vkUnmapMemory(device_, cellTypeMemory_);
    if (device_ && mappedPressureA_) vkUnmapMemory(device_, pressureAMemory_);
    if (device_ && mappedPressureB_) vkUnmapMemory(device_, pressureBMemory_);
    if (device_ && mappedDivergence_) vkUnmapMemory(device_, divergenceMemory_);
    if (device_ && mappedEnvironment_)
      vkUnmapMemory(device_, environmentMemory_);
    if (device_ && particleBuffer_) vkDestroyBuffer(device_, particleBuffer_, nullptr);
    if (device_ && parameterBuffer_) vkDestroyBuffer(device_, parameterBuffer_, nullptr);
    if (device_ && gridBuffer_) vkDestroyBuffer(device_, gridBuffer_, nullptr);
    if (device_ && preForceGridBuffer_)
      vkDestroyBuffer(device_, preForceGridBuffer_, nullptr);
    if (device_ && gridWeightBuffer_)
      vkDestroyBuffer(device_, gridWeightBuffer_, nullptr);
    if (device_ && cellHeadsBuffer_)
      vkDestroyBuffer(device_, cellHeadsBuffer_, nullptr);
    if (device_ && particleNextBuffer_)
      vkDestroyBuffer(device_, particleNextBuffer_, nullptr);
    if (device_ && p2gWeightSumsBuffer_)
      vkDestroyBuffer(device_, p2gWeightSumsBuffer_, nullptr);
    if (device_ && countBuffer_) vkDestroyBuffer(device_, countBuffer_, nullptr);
    if (device_ && cellTypeBuffer_) vkDestroyBuffer(device_, cellTypeBuffer_, nullptr);
    if (device_ && pressureABuffer_) vkDestroyBuffer(device_, pressureABuffer_, nullptr);
    if (device_ && pressureBBuffer_) vkDestroyBuffer(device_, pressureBBuffer_, nullptr);
    if (device_ && divergenceBuffer_) vkDestroyBuffer(device_, divergenceBuffer_, nullptr);
    if (device_ && particleMemory_) vkFreeMemory(device_, particleMemory_, nullptr);
    if (device_ && parameterMemory_) vkFreeMemory(device_, parameterMemory_, nullptr);
    if (device_ && gridMemory_) vkFreeMemory(device_, gridMemory_, nullptr);
    if (device_ && preForceGridMemory_)
      vkFreeMemory(device_, preForceGridMemory_, nullptr);
    if (device_ && gridWeightMemory_)
      vkFreeMemory(device_, gridWeightMemory_, nullptr);
    if (device_ && cellHeadsMemory_)
      vkFreeMemory(device_, cellHeadsMemory_, nullptr);
    if (device_ && particleNextMemory_)
      vkFreeMemory(device_, particleNextMemory_, nullptr);
    if (device_ && p2gWeightSumsMemory_)
      vkFreeMemory(device_, p2gWeightSumsMemory_, nullptr);
    if (device_ && countMemory_) vkFreeMemory(device_, countMemory_, nullptr);
    if (device_ && cellTypeMemory_) vkFreeMemory(device_, cellTypeMemory_, nullptr);
    if (device_ && pressureAMemory_) vkFreeMemory(device_, pressureAMemory_, nullptr);
    if (device_ && pressureBMemory_) vkFreeMemory(device_, pressureBMemory_, nullptr);
    if (device_ && divergenceMemory_) vkFreeMemory(device_, divergenceMemory_, nullptr);
    if (device_ && surfaceDensityBuffer_)
      vkDestroyBuffer(device_, surfaceDensityBuffer_, nullptr);
    if (device_ && smoothedSurfaceDensityBuffer_)
      vkDestroyBuffer(device_, smoothedSurfaceDensityBuffer_, nullptr);
    if (device_ && surfaceMeshBuffer_)
      vkDestroyBuffer(device_, surfaceMeshBuffer_, nullptr);
    if (device_ && surfaceDrawCommandBuffer_)
      vkDestroyBuffer(device_, surfaceDrawCommandBuffer_, nullptr);
    if (device_ && environmentBuffer_)
      vkDestroyBuffer(device_, environmentBuffer_, nullptr);
    if (device_ && surfaceDensityMemory_)
      vkFreeMemory(device_, surfaceDensityMemory_, nullptr);
    if (device_ && smoothedSurfaceDensityMemory_)
      vkFreeMemory(device_, smoothedSurfaceDensityMemory_, nullptr);
    if (device_ && surfaceMeshMemory_)
      vkFreeMemory(device_, surfaceMeshMemory_, nullptr);
    if (device_ && surfaceDrawCommandMemory_)
      vkFreeMemory(device_, surfaceDrawCommandMemory_, nullptr);
    if (device_ && environmentMemory_)
      vkFreeMemory(device_, environmentMemory_, nullptr);
    if (device_ && depthView_) vkDestroyImageView(device_, depthView_, nullptr);
    if (device_ && depthImage_) vkDestroyImage(device_, depthImage_, nullptr);
    if (device_ && depthMemory_) vkFreeMemory(device_, depthMemory_, nullptr);
    for (auto view : imageViews_) if (device_ && view) vkDestroyImageView(device_, view, nullptr);
    if (device_ && swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    if (device_) vkDestroyDevice(device_, nullptr);
    if (instance_ && surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    if (instance_ && debugMessenger_) {
      const auto destroyMessenger =
          reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
              vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
      if (destroyMessenger) destroyMessenger(instance_, debugMessenger_, nullptr);
    }
    if (instance_) vkDestroyInstance(instance_, nullptr);
  }

  HWND window_ = nullptr;
  ValidationStats *validationStats_ = nullptr;
  bool damBreakScene_ = false;
  bool clampDt_ = true;
  float lastDt_ = 0.0F;
  uint32_t minImageCount_ = 2;
  std::function<void(VkCommandBuffer)> overlay_;
  size_t particleCount_ = 0;
  uint32_t gridResolution_ = 24;
  float gridSpacing_ = 1.0F / 24.0F;
  bool damBreakBenchmark_ = false;
  bool renderEnabled_ = true;
  bool collectParticleMetrics_ = false;
  bool profilingEnabled_ = false;
  bool validationEnabled_ = true;
  SimulationMethod method_ = SimulationMethod::Standard;
  RenderMode renderMode_ = RenderMode::Surface;
  bool largePointsSupported_ = false;
  float maxPointSize_ = 1.0F;
  float previousDt_ = 0.01F;
  float phaseReferenceMass_ = 0.0F;
  uint32_t gridCellCount_ = 0;
  uint32_t surfaceCellCount_ = 0;
  uint32_t surfaceCubeCount_ = 0;
  uint32_t environmentVertexCount_ = 0;
  VkDeviceSize surfaceVertexCapacity_ = 0;
  uint32_t pressureIterations_ = 40;
  VkInstance instance_ = VK_NULL_HANDLE;
  VkSurfaceKHR surface_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t queueFamily_ = 0;
  uint32_t timestampValidBits_ = 64;
  double timestampPeriodNs_ = 1.0;
  std::string deviceName_;
  // Bytes this renderer allocated with vkAllocateMemory, per memory heap,
  // and each allocation's heap and size in creation order.
  std::array<VkDeviceSize, VK_MAX_MEMORY_HEAPS> allocatedHeapBytes_{};
  std::vector<std::pair<uint32_t, VkDeviceSize>> allocations_;
  bool memoryBudgetSupported_ = false;
  VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
  VkFormat surfaceFormat_ = VK_FORMAT_UNDEFINED;
  VkFormat depthFormat_ = VK_FORMAT_D32_SFLOAT;
  VkExtent2D extent_{};
  std::vector<VkImage> images_;
  std::vector<VkImageView> imageViews_;
  std::vector<VkImageLayout> imageLayouts_;
  VkImage depthImage_ = VK_NULL_HANDLE;
  VkDeviceMemory depthMemory_ = VK_NULL_HANDLE;
  VkImageView depthView_ = VK_NULL_HANDLE;
  bool depthInitialized_ = false;
  VkBuffer particleBuffer_ = VK_NULL_HANDLE;
  VkDeviceMemory particleMemory_ = VK_NULL_HANDLE;
  void *mappedParticles_ = nullptr;
  VkBuffer parameterBuffer_ = VK_NULL_HANDLE;
  VkDeviceMemory parameterMemory_ = VK_NULL_HANDLE;
  void *mappedParameters_ = nullptr;
  VkBuffer gridBuffer_=VK_NULL_HANDLE, countBuffer_=VK_NULL_HANDLE, cellTypeBuffer_=VK_NULL_HANDLE;
  VkBuffer preForceGridBuffer_ = VK_NULL_HANDLE;
  VkBuffer gridWeightBuffer_ = VK_NULL_HANDLE;
  VkBuffer cellHeadsBuffer_ = VK_NULL_HANDLE;
  VkBuffer particleNextBuffer_ = VK_NULL_HANDLE;
  VkBuffer p2gWeightSumsBuffer_ = VK_NULL_HANDLE;
  VkBuffer pressureABuffer_=VK_NULL_HANDLE, pressureBBuffer_=VK_NULL_HANDLE, divergenceBuffer_=VK_NULL_HANDLE;
  VkDeviceMemory gridMemory_=VK_NULL_HANDLE, countMemory_=VK_NULL_HANDLE, cellTypeMemory_=VK_NULL_HANDLE;
  VkDeviceMemory preForceGridMemory_ = VK_NULL_HANDLE;
  VkDeviceMemory gridWeightMemory_ = VK_NULL_HANDLE;
  VkDeviceMemory cellHeadsMemory_ = VK_NULL_HANDLE;
  VkDeviceMemory particleNextMemory_ = VK_NULL_HANDLE;
  VkDeviceMemory p2gWeightSumsMemory_ = VK_NULL_HANDLE;
  VkDeviceMemory pressureAMemory_=VK_NULL_HANDLE, pressureBMemory_=VK_NULL_HANDLE, divergenceMemory_=VK_NULL_HANDLE;
  void *mappedPreForceGrid_ = nullptr;
  void *mappedGridWeights_ = nullptr;
  VkBuffer surfaceDensityBuffer_ = VK_NULL_HANDLE;
  VkBuffer smoothedSurfaceDensityBuffer_ = VK_NULL_HANDLE;
  VkBuffer surfaceMeshBuffer_ = VK_NULL_HANDLE;
  VkBuffer surfaceDrawCommandBuffer_ = VK_NULL_HANDLE;
  VkDeviceMemory surfaceDensityMemory_ = VK_NULL_HANDLE;
  VkDeviceMemory smoothedSurfaceDensityMemory_ = VK_NULL_HANDLE;
  VkDeviceMemory surfaceMeshMemory_ = VK_NULL_HANDLE;
  VkDeviceMemory surfaceDrawCommandMemory_ = VK_NULL_HANDLE;
  VkBuffer environmentBuffer_ = VK_NULL_HANDLE;
  VkDeviceMemory environmentMemory_ = VK_NULL_HANDLE;
  void *mappedEnvironment_ = nullptr;
  void *mappedGrid_=nullptr, *mappedCounts_=nullptr, *mappedCellTypes_=nullptr;
  void *mappedPressureA_=nullptr, *mappedPressureB_=nullptr, *mappedDivergence_=nullptr;
  VkDescriptorSetLayout descriptorLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
  VkDescriptorSet particleSet_ = VK_NULL_HANDLE, pressureSetB_=VK_NULL_HANDLE;
  VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkPipeline surfacePipeline_ = VK_NULL_HANDLE;
  VkPipeline environmentPipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout computePipelineLayout_ = VK_NULL_HANDLE;
  std::vector<VkPipeline> passPipelines_;
  size_t extrapolationPipelineBase_ = 0;
  size_t densityPipelineBase_ = 0;
  // Position-only density correction; CG_DENSITY_CORRECTION=0 turns it off.
  bool densityCorrection_ = true;
  VkCommandPool commandPool_ = VK_NULL_HANDLE;
  VkCommandBuffer commandBuffer_ = VK_NULL_HANDLE;
  VkSemaphore imageAvailable_ = VK_NULL_HANDLE;
  std::vector<VkSemaphore> renderFinished_;
  VkFence frameFence_ = VK_NULL_HANDLE;
  VkQueryPool timestampQueryPool_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
};

LRESULT CALLBACK windowProcedure(HWND window, UINT message, WPARAM wParam, LPARAM lParam) {
  if (ImGui::GetCurrentContext() != nullptr &&
      ImGui_ImplWin32_WndProcHandler(window, message, wParam, lParam)) {
    return 1;
  }
  if (message == WM_DESTROY) { PostQuitMessage(0); return 0; }
  return DefWindowProcW(window, message, wParam, lParam);
}

double mean(const std::vector<double> &samples) {
  if (samples.empty()) return 0.0;
  return std::accumulate(samples.begin(), samples.end(), 0.0) /
         static_cast<double>(samples.size());
}

double percentile(std::vector<double> samples, double fraction) {
  if (samples.empty()) return 0.0;
  std::sort(samples.begin(), samples.end());
  const size_t index = static_cast<size_t>(
      std::ceil(fraction * static_cast<double>(samples.size()))) - 1U;
  return samples[std::min(index, samples.size() - 1U)];
}

// Time step whose displacement under the current max speed plus gravity
// reaches targetCfl cells: solves s*dt + g*dt^2 = targetCfl*h for dt.
float cflTimeStep(float maxSpeed, float targetCfl, uint32_t gridResolution) {
  const float targetCellDisplacement =
      targetCfl / static_cast<float>(gridResolution);
  const float acceleration = std::abs(kGravity);
  const float predictedDt =
      2.0F * targetCellDisplacement /
      (maxSpeed + std::sqrt(maxSpeed * maxSpeed +
                            4.0F * acceleration * targetCellDisplacement));
  return std::clamp(predictedDt, 0.0001F, 0.1F);
}

// Reads CG_VALIDATION: "0"/"off" disables the validation layer, "1"/"on"
// enables it (also in --benchmark-preview); unset keeps the mode's default.
bool validationRequested(bool modeDefault) {
  char value[16] = {};
  const DWORD length =
      GetEnvironmentVariableA("CG_VALIDATION", value, sizeof(value));
  if (length == 0 || length >= sizeof(value)) return modeDefault;
  std::string text(value);
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (text == "0" || text == "off" || text == "false") return false;
  if (text == "1" || text == "on" || text == "true") return true;
  return modeDefault;
}

// Validation-log path: <csv stem>.validation.log next to a benchmark CSV,
// or CG_VALIDATION_LOG / preview_validation.log for the interactive preview.
std::filesystem::path validationLogPath(const std::filesystem::path &csvPath) {
  if (!csvPath.empty()) {
    std::filesystem::path log = csvPath;
    log.replace_extension(".validation.log");
    return log;
  }
  char value[MAX_PATH] = {};
  const DWORD length =
      GetEnvironmentVariableA("CG_VALIDATION_LOG", value, sizeof(value));
  if (length > 0 && length < sizeof(value)) return value;
  return "preview_validation.log";
}

// Writes the validation columns of one CSV row: running totals, or NA when
// the layer was not active (a zero would then claim a clean run).
void writeValidationColumns(std::ostream &csv, const ValidationStats &stats) {
  if (stats.state() == ValidationStats::State::Active) {
    csv << ',' << stats.errors() << ',' << stats.warnings();
  } else {
    csv << ",NA,NA";
  }
}

struct MethodChoice {
  SimulationMethod method;
  const char *label;
};
constexpr std::array<MethodChoice, 5> kMethodChoices{{
    {SimulationMethod::Standard, "Standard FLIP"},
    {SimulationMethod::StFlip, "ST-FLIP"},
    {SimulationMethod::StFlipNoPhase, "ST-FLIP, no phase field"},
    {SimulationMethod::StFlipLinearSpace, "ST-FLIP, linear space weights"},
    {SimulationMethod::StTemporalOnly, "ST temporal only"},
}};

// Dear ImGui on the preview window: Win32 input plus the Vulkan backend,
// drawn with dynamic rendering into the renderer's colour/depth formats.
// Declare it after the renderer so it shuts down before the device goes.
class ImGuiOverlay {
public:
  ImGuiOverlay(HWND window, PointRenderer &renderer) : renderer_(renderer) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();
    const float scale = ImGui_ImplWin32_GetDpiScaleForHwnd(window);
    ImGuiStyle &style = ImGui::GetStyle();
    style.ScaleAllSizes(scale);
    style.FontScaleDpi = scale;
    if (!ImGui_ImplWin32_Init(window)) {
      ImGui::DestroyContext();
      throw std::runtime_error("ImGui_ImplWin32_Init failed.");
    }
    const PointRenderer::OverlayTarget target = renderer.overlayTarget();
    colorFormat_ = target.colorFormat;
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_3;
    info.Instance = target.instance;
    info.PhysicalDevice = target.physical;
    info.Device = target.device;
    info.QueueFamily = target.queueFamily;
    info.Queue = target.queue;
    info.DescriptorPoolSize = 8;
    info.MinImageCount = target.minImageCount;
    info.ImageCount = target.imageCount;
    info.UseDynamicRendering = true;
    VkPipelineRenderingCreateInfo &rendering =
        info.PipelineInfoMain.PipelineRenderingCreateInfo;
    rendering = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &colorFormat_;
    rendering.depthAttachmentFormat = target.depthFormat;
    info.CheckVkResultFn = [](VkResult result) {
      if (result != VK_SUCCESS) {
        std::cerr << "ImGui Vulkan backend error: "
                  << static_cast<int>(result) << '\n';
      }
    };
    if (!ImGui_ImplVulkan_Init(&info)) {
      ImGui_ImplWin32_Shutdown();
      ImGui::DestroyContext();
      throw std::runtime_error("ImGui_ImplVulkan_Init failed.");
    }
    renderer_.setOverlay([](VkCommandBuffer commandBuffer) {
      if (ImDrawData *drawData = ImGui::GetDrawData()) {
        ImGui_ImplVulkan_RenderDrawData(drawData, commandBuffer);
      }
    });
  }
  ~ImGuiOverlay() {
    renderer_.setOverlay(nullptr);
    renderer_.waitIdle();
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
  }
  ImGuiOverlay(const ImGuiOverlay &) = delete;
  ImGuiOverlay &operator=(const ImGuiOverlay &) = delete;

  void newFrame() {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
  }

private:
  PointRenderer &renderer_;
  VkFormat colorFormat_ = VK_FORMAT_UNDEFINED;
};

} // namespace

int main(int argc, char **argv) {
  if (!SetProcessDpiAwarenessContext(
          DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)) {
    const DWORD dpiError = GetLastError();
    if (dpiError == ERROR_INVALID_PARAMETER) {
      if (!SetProcessDPIAware() && GetLastError() != ERROR_ACCESS_DENIED) {
        std::cerr << "Could not enable Windows DPI awareness.\n";
        return 1;
      }
    } else if (dpiError != ERROR_ACCESS_DENIED) {
      std::cerr << "Could not enable Windows DPI awareness (error "
                << dpiError << ").\n";
      return 1;
    }
  }

  size_t count = 50000;
  uint32_t gridResolution = 24;
  uint32_t pressureIterations = 40;
  SimulationMethod simulationMethod = SimulationMethod::Standard;
  RenderMode renderMode = RenderMode::Surface;
  bool benchmark = false;
  uint32_t benchmarkSteps = 0;
  float targetCfl = 0.0F;
  std::filesystem::path csvPath;
  const auto parseGridResolution = [](const char *argument) {
    const unsigned long parsed = std::stoul(argument);
    if (parsed != 24UL && parsed != 32UL && parsed != 40UL) {
      throw std::invalid_argument("unsupported grid resolution");
    }
    return static_cast<uint32_t>(parsed);
  };
  const auto parsePressureIterations = [](const char *argument) {
    size_t parsedLength = 0;
    const unsigned long long parsed =
        std::stoull(argument, &parsedLength);
    if (parsedLength != std::string(argument).size() ||
        parsed == 0ULL || parsed > UINT32_MAX) {
      throw std::invalid_argument("invalid Jacobi iteration count");
    }
    return static_cast<uint32_t>(parsed);
  };
  const auto parseSimulationMethod = [](const char *argument) {
    const std::string parsed(argument);
    if (parsed == "standard") return SimulationMethod::Standard;
    if (parsed == "st-temporal-only")
      return SimulationMethod::StTemporalOnly;
    if (parsed == "st-no-phase") return SimulationMethod::StFlipNoPhase;
    if (parsed == "st-linear-space")
      return SimulationMethod::StFlipLinearSpace;
    if (parsed == "st-flip") return SimulationMethod::StFlip;
    throw std::invalid_argument("unsupported simulation method");
  };
  const auto parseRenderMode = [](const char *argument) {
    const std::string parsed(argument);
    if (parsed == "surface") return RenderMode::Surface;
    if (parsed == "particles") return RenderMode::Particles;
    throw std::invalid_argument("unsupported render mode");
  };
  const auto isRenderModeArgument = [](const char *argument) {
    const std::string parsed(argument);
    return parsed == "surface" || parsed == "particles";
  };
  if (argc > 1 && std::string(argv[1]) == "--help") {
    std::cout << "Usage:\n"
                 "  cg_particle_preview [particle-count] "
                 "[grid-resolution: 24|32|40] "
                 "[render-mode: surface|particles]\n"
                 "  cg_particle_preview --benchmark <particle-count> <steps> "
                 "<target-cfl> <output.csv> [grid-resolution: 24|32|40] "
                 "[jacobi-iterations] [method: standard|st-flip|st-no-phase|"
                 "st-linear-space|st-temporal-only] "
                 "[render-mode: surface|particles]\n"
                 "  cg_particle_preview --benchmark-visible <particle-count> "
                 "<steps> <target-cfl> <output.csv> "
                 "[grid-resolution: 24|32|40] [jacobi-iterations] "
                 "[method: standard|st-flip|st-no-phase|"
                 "st-linear-space|st-temporal-only] "
                 "[render-mode: surface|particles]\n"
                 "  cg_particle_preview --benchmark-preview <particle-count> "
                 "<frames> <output.csv> [grid-resolution: 24|32|40] "
                 "[method: standard|st-flip|st-no-phase|st-linear-space|"
                 "st-temporal-only] [render-mode: surface|particles]\n";
    return 0;
  }
  const std::string mode = argc > 1 ? argv[1] : "";
  const bool benchmarkVisible = mode == "--benchmark-visible";
  const bool sustainedPreviewBenchmark = mode == "--benchmark-preview";
  if (sustainedPreviewBenchmark) {
    if (argc < 5 || argc > 8) {
      std::cerr << "Usage: cg_particle_preview --benchmark-preview "
                   "<particle-count> <frames> <output.csv> "
                   "[grid-resolution: 24|32|40] [method: standard|st-flip|"
                   "st-no-phase|st-linear-space|st-temporal-only] "
                   "[render-mode: surface|particles]\n";
      return 2;
    }
    try {
      count = std::stoull(argv[2]);
      const unsigned long parsedFrames = std::stoul(argv[3]);
      if (parsedFrames > UINT32_MAX) {
        throw std::out_of_range("frame count");
      }
      benchmarkSteps = static_cast<uint32_t>(parsedFrames);
      csvPath = argv[4];
      if (argc >= 6) gridResolution = parseGridResolution(argv[5]);
      if (argc >= 7) {
        if (isRenderModeArgument(argv[6])) {
          renderMode = parseRenderMode(argv[6]);
        } else {
          simulationMethod = parseSimulationMethod(argv[6]);
        }
      }
      if (argc == 8) renderMode = parseRenderMode(argv[7]);
    } catch (const std::exception &) {
      std::cerr << "Invalid preview benchmark arguments.\n";
      return 2;
    }
    if (benchmarkSteps == 0) {
      std::cerr << "Preview benchmark frames must be positive.\n";
      return 2;
    }
    benchmark = true;
  } else if (mode == "--benchmark" || benchmarkVisible) {
    if (argc < 6 || argc > 10) {
      std::cerr << "Usage: cg_particle_preview " << mode
                << " <particle-count> <steps> <target-cfl> <output.csv> "
                   "[grid-resolution: 24|32|40] [jacobi-iterations] "
                   "[method: standard|st-flip|st-no-phase|st-linear-space|"
                   "st-temporal-only] [render-mode: surface|particles]\n";
      return 2;
    }
    try {
      count = std::stoull(argv[2]);
      const unsigned long parsedSteps = std::stoul(argv[3]);
      if (parsedSteps > UINT32_MAX) {
        throw std::out_of_range("step count");
      }
      benchmarkSteps = static_cast<uint32_t>(parsedSteps);
      targetCfl = std::stof(argv[4]);
      csvPath = argv[5];
      if (argc >= 7) gridResolution = parseGridResolution(argv[6]);
      if (argc >= 8) {
        pressureIterations = parsePressureIterations(argv[7]);
      }
      if (argc >= 9) {
        if (isRenderModeArgument(argv[8])) {
          renderMode = parseRenderMode(argv[8]);
        } else {
          simulationMethod = parseSimulationMethod(argv[8]);
        }
      }
      if (argc == 10) renderMode = parseRenderMode(argv[9]);
    } catch (const std::exception &) {
      std::cerr << "Invalid benchmark arguments.\n";
      return 2;
    }
    if (benchmarkSteps == 0 || !std::isfinite(targetCfl) ||
        targetCfl <= 0.0F) {
      std::cerr << "Benchmark steps and target CFL must be positive.\n";
      return 2;
    }
    benchmark = true;
  } else if (argc > 1) {
    if (argc > 4) {
      std::cerr << "Usage: cg_particle_preview [particle-count] "
                   "[grid-resolution: 24|32|40] "
                   "[render-mode: surface|particles]\n";
      return 2;
    }
    try {
      count = std::stoull(argv[1]);
      if (argc >= 3) {
        if (isRenderModeArgument(argv[2])) {
          renderMode = parseRenderMode(argv[2]);
        } else {
          gridResolution = parseGridResolution(argv[2]);
        }
      }
      if (argc == 4) renderMode = parseRenderMode(argv[3]);
    } catch (const std::exception &) {
      MessageBoxW(nullptr,
                  L"Usage: cg_particle_preview [particle-count] "
                  L"[grid-resolution: 24|32|40] "
                  L"[render-mode: surface|particles]",
                  L"Invalid argument", MB_ICONERROR);
      return 2;
    }
  }
  if (count == 0 || count > 500000) {
    std::cerr << "Particle count must be 1..500000.\n";
    return 2;
  }

  // Validation stays off by default in --benchmark-preview so it does not
  // distort frame times; CG_VALIDATION overrides the default in every mode.
  const bool validationEnabled =
      validationRequested(!sustainedPreviewBenchmark);
  ValidationStats validationStats;
  if (validationEnabled) {
    const std::string context =
        std::string("mode=") +
        (sustainedPreviewBenchmark ? "sustained-preview"
         : benchmarkVisible        ? "benchmark-visible"
         : benchmark               ? "benchmark"
                                   : "interactive-preview") +
        ",particle_count=" + std::to_string(count) +
        ",grid=" + std::to_string(gridResolution) +
        ",method=" + simulationMethodName(simulationMethod) +
        (benchmark ? ",csv=" + csvPath.filename().string() : std::string());
    validationStats.openLog(validationLogPath(csvPath), context);
  }

  std::ofstream benchmarkCsv;
  if (benchmark) {
    benchmarkCsv.open(csvPath, std::ios::out | std::ios::trunc);
    if (!benchmarkCsv) {
      std::cerr << "Could not open benchmark CSV: " << csvPath.string()
                << '\n';
      return 1;
    }
    if (sustainedPreviewBenchmark) {
      benchmarkCsv << "# mode=sustained-preview,particle_count=" << count
                   << ",frames=" << benchmarkSteps
                   << ",method=" << simulationMethodName(simulationMethod)
                   << ",render_mode=" << renderModeName(renderMode)
                   << ",grid=" << gridResolution << 'x' << gridResolution
                   << 'x' << gridResolution
                   << ",warmup_frames=" << kSustainedPreviewWarmupFrames
                   << ",fixed_dt=" << kSustainedPreviewDt
                   << ",validation="
                   << (validationEnabled ? "enabled" : "disabled") << '\n';
    } else {
      benchmarkCsv << "# scene=3d-dam-break-with-cube-and-cone,domain=1x1x1,"
                      "dam_block=0.12:0.42,0.12:0.68,0.12:0.88,"
                      "cube_obstacle=0.72:0.88,0:0.16,0.12:0.28,"
                      "cone_obstacle=center_xz:0.20:0.80,radius:0.12,"
                      "base_y:0,height:0.32,grid="
                   << gridResolution << 'x' << gridResolution << 'x'
                   << gridResolution
                   << ",pressure_iterations=" << pressureIterations
                   << ",particle_count="
                   << count << ",steps=" << benchmarkSteps
                   << ",method=" << simulationMethodName(simulationMethod)
                   << ",render_mode=" << renderModeName(renderMode)
                   << '\n'
                   << "# target_cfl=" << targetCfl
                   << ",analytic_initial_volume="
                   << 0.30 * 0.56 * 0.76 -
                          3.141592653589793 * 0.075 * 0.075 * 0.20 / 3.0
                   << ",volume_metric=particle-density-iso0.5(samples="
                   << fluidVolumeSamples(gridResolution)
                   << "^3;kernel=poly6;radius=" << kFluidVolumeKernelRadius
                   << ";rest_density=N/analytic_initial_volume;"
                      "walls=one_grid_cell),"
                      "column_volume_metric=settled-layer-upper-bound("
                      "3x3-column-max-particle-height+half-rest-spacing;"
                      "loss_vs_analytic_initial_volume),"
                      "legacy_volume_metric=occupied-cell-density-estimate,"
                      "divergence_metric=fluid-cell-rms-before-after-projection,"
                      "energy_metric=particle-mean-per-unit-mass("
                      "potential_from_floor;kinetic_energy_loss="
                      "(E0-PE-KE)/(E0-PE);mechanical_energy_loss=(E0-E)/E0),"
                      "bandwidth=footprint-model-over-gpu-time\n";
    }
    benchmarkCsv << std::setprecision(9);
  }
  const bool renderEnabled =
      !benchmark || benchmarkVisible || sustainedPreviewBenchmark;
  HWND window = nullptr;
  if (renderEnabled) {
    const wchar_t *className = L"CGVulkanPointPreview";
    HINSTANCE instance = GetModuleHandleW(nullptr);
    WNDCLASSW wc{};
    wc.lpfnWndProc = windowProcedure;
    wc.hInstance = instance;
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.lpszClassName = className;
    if (!RegisterClassW(&wc)) {
      MessageBoxW(nullptr, L"Could not register window class.",
                  L"Vulkan Preview", MB_ICONERROR);
      return 1;
    }
    const DWORD windowStyle = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT windowRect{0, 0, 1920, 1080};
    AdjustWindowRect(&windowRect, windowStyle, FALSE);
    const int windowWidth = windowRect.right - windowRect.left;
    const int windowHeight = windowRect.bottom - windowRect.top;
    const int windowX =
        std::max(0, (GetSystemMetrics(SM_CXSCREEN) - windowWidth) / 2);
    const int windowY =
        std::max(0, (GetSystemMetrics(SM_CYSCREEN) - windowHeight) / 2);
    window = CreateWindowExW(0, className, L"CG Vulkan Particle Preview",
                             windowStyle, windowX, windowY, windowWidth,
                             windowHeight, nullptr, nullptr, instance, nullptr);
    if (!window) {
      MessageBoxW(nullptr, L"Could not create preview window.",
                  L"Vulkan Preview", MB_ICONERROR);
      return 1;
    }
    ShowWindow(window, SW_SHOWDEFAULT);
  }

  // Appends the run's validation totals to the CSV and the log, and prints
  // them. The CSV line repeats the last row's running totals as a summary.
  const auto finishValidation = [&]() {
    validationStats.close();
    const bool active =
        validationStats.state() == ValidationStats::State::Active;
    if (benchmarkCsv.is_open()) {
      if (active) {
        benchmarkCsv << "# validation_errors=" << validationStats.errors()
                     << ",validation_warnings=" << validationStats.warnings()
                     << ",general_messages="
                     << validationStats.generalMessages() << '\n';
      } else {
        benchmarkCsv << "# validation_errors=NA,validation_warnings=NA,"
                        "general_messages=NA\n";
      }
      benchmarkCsv.flush();
    }
    if (active) {
      std::cout << "Vulkan validation: " << validationStats.errors()
                << " errors, " << validationStats.warnings()
                << " warnings, " << validationStats.generalMessages()
                << " loader/general messages (log: "
                << validationStats.logPath().string() << ")\n";
    } else {
      std::cout << "Vulkan validation: "
                << ValidationStats::stateName(validationStats.state())
                << '\n';
    }
  };

  uint32_t completedBenchmarkSteps = 0;
  try {
    PointRenderer renderer;
    renderer.initialize(window, count, gridResolution, pressureIterations,
                        benchmark, renderEnabled,
                        !sustainedPreviewBenchmark, benchmark,
                        validationEnabled, simulationMethod, renderMode,
                        &validationStats);
    // Interactive preview only: the ImGui panel, starting on the dam-break
    // scene with a CFL-driven step so it matches the benchmark setup.
    std::unique_ptr<ImGuiOverlay> overlay;
    int methodIndex = 0;
    for (size_t index = 0; index < kMethodChoices.size(); ++index) {
      if (kMethodChoices[index].method == simulationMethod) {
        methodIndex = static_cast<int>(index);
      }
    }
    bool previewDamBreak = true;
    bool previewCflDriven = true;
    float previewTargetCfl = 1.0F;
    float previewMaxSpeed = 0.0F;
    float previewFps = 0.0F;
    double previewSimTime = 0.0;
    uint32_t previewFrame = 0;
    // CG_PREVIEW_SMOKE_FRAMES=N: run N frames, switch method half-way, exit.
    uint32_t previewSmokeFrames = 0;
    {
      char value[16] = {};
      const DWORD length = GetEnvironmentVariableA(
          "CG_PREVIEW_SMOKE_FRAMES", value, sizeof(value));
      if (length > 0 && length < sizeof(value)) {
        previewSmokeFrames = static_cast<uint32_t>(
            std::strtoul(value, nullptr, 10));
      }
    }
    if (!benchmark) {
      overlay = std::make_unique<ImGuiOverlay>(window, renderer);
      renderer.resetSimulation(simulationMethod, previewDamBreak);
    }
    double initialEstimatedVolume = 0.0;
    double initialPhaseFieldVolume = 0.0;
    double initialFluidVolume = 0.0;
    double maxFluidVolumeLossPercent = 0.0;
    double initialMechanicalEnergy = 0.0;
    double initialPotentialEnergy = 0.0;
    const StepTrafficModel trafficModel = stepTrafficModel(
        count, renderer.gridCellCount(), renderer.pressureIterations(),
        renderer.densityCorrection());
    std::unique_ptr<FluidVolumeEstimator> fluidVolumeEstimator;
    double benchmarkSimulatedTime = 0.0;
    float benchmarkDt = 0.01F;
    if (benchmark && !sustainedPreviewBenchmark) {
      renderer.draw(0.0F);
      const PointRenderer::BenchmarkMetrics initialMetrics =
          renderer.collectBenchmarkMetrics();
      initialEstimatedVolume = initialMetrics.estimatedFluidVolume;
      initialPhaseFieldVolume = initialMetrics.phaseFieldVolume;
      fluidVolumeEstimator = std::make_unique<FluidVolumeEstimator>(
          fluidVolumeSamples(gridResolution), kFluidVolumeKernelRadius,
          static_cast<double>(count) / kAnalyticInitialFluidVolume,
          insideSceneObstacle, 1.0 / static_cast<double>(gridResolution));
      initialFluidVolume =
          renderer.measureFluidVolume(*fluidVolumeEstimator).volume;
      if (initialFluidVolume <= 0.0) {
        throw std::runtime_error("Initial particle-density volume is zero.");
      }
      if (initialEstimatedVolume <= 0.0) {
        throw std::runtime_error(
            "Initial voxelized fluid volume estimate is zero.");
      }
      const PointRenderer::ParticleEnergy initialEnergy =
          renderer.measureParticleEnergy();
      initialMechanicalEnergy =
          initialEnergy.kinetic + initialEnergy.potential;
      initialPotentialEnergy = initialEnergy.potential;
      if (initialMechanicalEnergy <= 0.0) {
        throw std::runtime_error("Initial mechanical energy is zero.");
      }
      benchmarkCsv << "# device=" << renderer.deviceName()
                   << ",method=" << simulationMethodName(simulationMethod)
                   << ",grid_v0=" << initialEstimatedVolume
                   << ",phase_field_v0=" << initialPhaseFieldVolume
                   << ",fluid_volume_v0=" << initialFluidVolume
                   << ",density_correction="
                   << (renderer.densityCorrection() ? "on" : "off")
                   << ",density_correction_iterations="
                   << (renderer.densityCorrection()
                           ? kDensityCorrectionIterations
                           : 0U)
                   << ",validation_layer="
                   << ValidationStats::stateName(validationStats.state())
                   << ",validation_log="
                   << (validationEnabled
                           ? validationStats.logPath().filename().string()
                           : std::string("none"))
                   << ",energy_e0=" << initialMechanicalEnergy
                   << ",energy_pe0=" << initialPotentialEnergy << '\n'
                   << "# " << renderer.memoryReport("vram_") << '\n'
                   << "# " << trafficModelReport(trafficModel) << '\n'
                   << "step,simulation_time_sec,dt,max_speed,cfl,"
                      "fluid_volume,fluid_volume_loss_percent,"
                      "fluid_density_ratio,column_volume,"
                      "column_volume_loss_percent,"
                      "initial_fluid_volume,estimated_fluid_volume,"
                      "occupied_cell_volume_loss_percent,phase_field_volume,"
                      "phase_field_volume_loss_percent,"
                      "grid_deposited_particle_count,"
                      "grid_deposit_particle_delta,"
                      "fluid_cell_particle_count,"
                      "particles_inside_obstacles,grid_mass_volume,"
                      "uncapped_fluid_volume,"
                      "occupancy_clipping_loss_percent,"
                      "saturated_fluid_cells,"
                      "pre_projection_divergence_rms,"
                      "post_projection_divergence_rms,"
                      "divergence_reduction_percent,"
                      "kinetic_energy,potential_energy,mechanical_energy,"
                      "kinetic_energy_loss_percent,"
                      "mechanical_energy_loss_percent,"
                      "gpu_frame_time_ms,host_wall_time_ms";
      for (size_t pass = 0; pass < kGpuFrameTimingIndex; ++pass) {
        benchmarkCsv << ',' << gpuPassName(pass, renderMode)
                    << "_gpu_ms";
      }
      for (const char *groupName : kGpuPassGroupNames) {
        benchmarkCsv << ',' << groupName << "_gpu_ms";
      }
      writeBandwidthHeader(benchmarkCsv);
      for (size_t slice = 0; slice < kDensitySliceCount; ++slice) {
        benchmarkCsv << ",slice_particles_y_" << slice;
      }
      // Running totals of validation messages since instance creation.
      benchmarkCsv << ",validation_errors,validation_warnings\n";
      benchmarkCsv.flush();
    }
    if (sustainedPreviewBenchmark) {
      for (uint32_t frame = 0; frame < kSustainedPreviewWarmupFrames;
           ++frame) {
        renderer.draw(kSustainedPreviewDt);
      }
      (void)renderer.collectGpuTimings();
      const VkExtent2D extent = renderer.swapchainExtent();
      benchmarkCsv << "# device=" << renderer.deviceName()
                   << ",resolution=" << extent.width << 'x' << extent.height
                   << ",pressure_iterations=" << renderer.pressureIterations()
                   << ",validation_layer="
                   << ValidationStats::stateName(validationStats.state())
                   << ",validation_log="
                   << (validationEnabled
                           ? validationStats.logPath().filename().string()
                           : std::string("none"))
                   << '\n'
                   << "# " << renderer.memoryReport("vram_") << '\n'
                   << "# " << trafficModelReport(trafficModel) << '\n'
                   << "frame,dt,host_frame_ms,gpu_frame_ms";
      for (size_t pass = 0; pass < kGpuFrameTimingIndex; ++pass) {
        benchmarkCsv << ',' << gpuPassName(pass, renderMode)
                    << "_gpu_ms";
      }
      for (const char *groupName : kGpuPassGroupNames) {
        benchmarkCsv << ',' << groupName << "_gpu_ms";
      }
      writeBandwidthHeader(benchmarkCsv);
      benchmarkCsv << ",validation_errors,validation_warnings\n";
      benchmarkCsv.flush();
    }
    auto previous = std::chrono::steady_clock::now();
    auto fpsStart = previous;
    uint32_t frames = 0;
    float maxObservedCfl = 0.0F;
    double maxVolumeErrorPercent = 0.0;
    double totalCfl = 0.0;
    double totalPreProjectionDivergenceRms = 0.0;
    double totalPostProjectionDivergenceRms = 0.0;
    double totalDivergenceReductionPercent = 0.0;
    uint32_t movingSteps = 0;
    double totalGpuFrameTimeMs = 0.0;
    double totalHostWallTimeMs = 0.0;
    std::array<std::vector<double>, kGpuPassTimingCount> gpuPassSamples;
    std::array<std::vector<double>, kGpuPassGroupCount> gpuPassGroupSamples;
    std::vector<double> gpuFrameSamples;
    MSG message{};
    bool running = true;
    uint32_t benchmarkStep = 0;
    uint32_t skippedPreviewFrames = 0;
    while (running) {
      if (!benchmark || benchmarkVisible || sustainedPreviewBenchmark) {
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
          if (message.message == WM_QUIT) { running = false; break; }
          TranslateMessage(&message);
          DispatchMessageW(&message);
        }
      }
      if (!running) break;
      auto now = std::chrono::steady_clock::now();
      float dt = std::clamp(std::chrono::duration<float>(now - previous).count(), 0.0F, 0.05F);
      previous = now;
      float stepDt = sustainedPreviewBenchmark
                         ? kSustainedPreviewDt
                         : benchmark ? benchmarkDt : dt;
      if (overlay) {
        // Max speed after the previous step drives the CFL step and the
        // panel's measured CFL (the speed the last dt was applied with is
        // close enough for display).
        previewMaxSpeed = renderer.maxParticleSpeed();
        overlay->newFrame();
        int nextMethod = methodIndex;
        bool nextDamBreak = previewDamBreak;
        bool resetRequested = false;
        ImGui::SetNextWindowPos(ImVec2(16.0F, 16.0F), ImGuiCond_FirstUseEver);
        ImGui::Begin("FLIP controls", nullptr,
                     ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::SeparatorText("Method (switching resets the scene)");
        for (size_t index = 0; index < 2; ++index) {
          ImGui::RadioButton(kMethodChoices[index].label, &nextMethod,
                             static_cast<int>(index));
          if (index == 0) ImGui::SameLine();
        }
        if (ImGui::TreeNode("Ablations")) {
          for (size_t index = 2; index < kMethodChoices.size(); ++index) {
            ImGui::RadioButton(kMethodChoices[index].label, &nextMethod,
                               static_cast<int>(index));
          }
          ImGui::TreePop();
        }
        ImGui::SeparatorText("Scene");
        if (ImGui::RadioButton("Dam break", nextDamBreak)) nextDamBreak = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("Random cube", !nextDamBreak)) {
          nextDamBreak = false;
        }
        resetRequested = ImGui::Button("Reset simulation");
        bool densityCorrection = renderer.densityCorrection();
        if (ImGui::Checkbox("Density correction", &densityCorrection)) {
          renderer.setDensityCorrection(densityCorrection);
        }
        ImGui::SeparatorText("Time step");
        ImGui::Checkbox("CFL-driven step", &previewCflDriven);
        ImGui::BeginDisabled(!previewCflDriven);
        ImGui::SliderFloat("Target CFL", &previewTargetCfl, 0.1F, 8.0F,
                           "%.2f");
        ImGui::EndDisabled();
        if (!previewCflDriven) {
          ImGui::TextDisabled("Real-time step: wall clock, 1/500..1/30 s");
        }
        ImGui::SeparatorText("Status");
        ImGui::Text("%s | %s | %zu particles | grid %u^3",
                    kMethodChoices[static_cast<size_t>(methodIndex)].label,
                    renderModeName(renderMode), count, gridResolution);
        ImGui::Text("%.1f FPS | step %u | t = %.3f s", previewFps,
                    renderer.frameCount(), previewSimTime);
        ImGui::Text("dt %.5f s | max speed %.3f | CFL %.2f",
                    renderer.lastDt(), previewMaxSpeed,
                    previewMaxSpeed * renderer.lastDt() *
                        static_cast<float>(gridResolution));
        ImGui::SeparatorText("Vulkan validation");
        if (validationStats.state() == ValidationStats::State::Active) {
          const bool clean =
              validationStats.errors() == 0 && validationStats.warnings() == 0;
          ImGui::TextColored(clean ? ImVec4(0.4F, 0.9F, 0.4F, 1.0F)
                                   : ImVec4(1.0F, 0.4F, 0.3F, 1.0F),
                             "%llu errors, %llu warnings",
                             static_cast<unsigned long long>(
                                 validationStats.errors()),
                             static_cast<unsigned long long>(
                                 validationStats.warnings()));
          ImGui::TextDisabled("log: %s",
                              validationStats.logPath().string().c_str());
        } else {
          ImGui::TextDisabled("layer %s",
                              ValidationStats::stateName(
                                  validationStats.state()));
        }
        ImGui::End();
        ImGui::Render();
        // Unattended smoke test: switch Standard <-> ST-FLIP half-way.
        if (previewSmokeFrames > 0 && previewFrame == previewSmokeFrames / 2) {
          nextMethod = methodIndex == 0 ? 1 : 0;
        }
        if (nextMethod != methodIndex || nextDamBreak != previewDamBreak ||
            resetRequested) {
          methodIndex = nextMethod;
          previewDamBreak = nextDamBreak;
          renderer.resetSimulation(
              kMethodChoices[static_cast<size_t>(methodIndex)].method,
              previewDamBreak);
          previewSimTime = 0.0;
          previewMaxSpeed = renderer.maxParticleSpeed();
        }
        renderer.setClampDt(!previewCflDriven);
        if (previewCflDriven) {
          stepDt = cflTimeStep(previewMaxSpeed, previewTargetCfl,
                               gridResolution);
        }
      }
      const auto stepStart = std::chrono::steady_clock::now();
      const bool submitted = renderer.draw(stepDt);
      if (sustainedPreviewBenchmark && !submitted) {
        // Nothing ran on the GPU, so the timestamps still hold the previous
        // frame: do not record this frame.
        ++skippedPreviewFrames;
        if (skippedPreviewFrames > 10U * benchmarkSteps) {
          throw std::runtime_error(
              "Preview benchmark: swapchain stayed out of date "
              "(window minimized or display off?).");
        }
        continue;
      }
      if (benchmark && !sustainedPreviewBenchmark) {
        benchmarkSimulatedTime += stepDt;
      }
      if (overlay) {
        previewSimTime += renderer.lastDt();
        ++previewFrame;
        if (previewSmokeFrames > 0 && previewFrame >= previewSmokeFrames) {
          std::cout << "Preview smoke test: " << previewFrame
                    << " frames, final method "
                    << kMethodChoices[static_cast<size_t>(methodIndex)].label
                    << ", max speed " << previewMaxSpeed << '\n';
          running = false;
        }
      }
      if (sustainedPreviewBenchmark) {
        const PointRenderer::GpuTimings timings =
            renderer.collectGpuTimings();
        const double hostWallTimeMs =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - stepStart)
                .count();
        if (!std::isfinite(timings.frameTimeMs) ||
            timings.frameTimeMs <= 0.0) {
          throw std::runtime_error(
              "Vulkan timestamp query returned an invalid preview frame time.");
        }
        benchmarkCsv << (benchmarkStep + 1U) << ',' << stepDt << ','
                     << hostWallTimeMs << ',' << timings.frameTimeMs;
        for (size_t pass = 0; pass < kGpuFrameTimingIndex; ++pass) {
          benchmarkCsv << ',' << timings.passTimesMs[pass];
          gpuPassSamples[pass].push_back(timings.passTimesMs[pass]);
        }
        for (size_t group = 0; group < kGpuPassGroupCount; ++group) {
          benchmarkCsv << ',' << timings.groupTimesMs[group];
          gpuPassGroupSamples[group].push_back(timings.groupTimesMs[group]);
        }
        writeBandwidthColumns(benchmarkCsv, trafficModel, count,
                              timings.frameTimeMs, timings.groupTimesMs);
        writeValidationColumns(benchmarkCsv, validationStats);
        benchmarkCsv << '\n';
        if (!benchmarkCsv) {
          throw std::runtime_error("Failed while writing benchmark CSV: " +
                                   csvPath.string());
        }
        gpuFrameSamples.push_back(timings.frameTimeMs);
        totalGpuFrameTimeMs += timings.frameTimeMs;
        totalHostWallTimeMs += hostWallTimeMs;
        ++benchmarkStep;
        completedBenchmarkSteps = benchmarkStep;
        if (benchmarkStep >= benchmarkSteps) {
          benchmarkCsv.flush();
          if (!benchmarkCsv) {
            throw std::runtime_error("Failed while flushing benchmark CSV: " +
                                     csvPath.string());
          }
          const VkExtent2D extent = renderer.swapchainExtent();
          const double meanHostFrameMs =
              totalHostWallTimeMs / benchmarkSteps;
          std::cout << "Sustained preview benchmark complete\n"
                    << "Particles: " << count << '\n'
                    << "Method: " << simulationMethodName(simulationMethod)
                    << '\n'
                    << "Render mode: " << renderModeName(renderMode)
                    << '\n'
                    << "Grid: " << gridResolution << 'x' << gridResolution
                    << 'x' << gridResolution << '\n'
                    << "Resolution: " << extent.width << 'x' << extent.height
                    << '\n'
                    << "Warmup frames: " << kSustainedPreviewWarmupFrames
                    << '\n'
                    << "Measured frames: " << benchmarkSteps << '\n';
          if (extent.width != 1920U || extent.height != 1080U) {
            std::cout << "WARNING: this is not a 1920x1080 result.\n";
          }
          std::cout << "Mean host frame time: " << meanHostFrameMs << " ms\n"
                    << "Host-loop throughput: "
                    << 1000.0 / meanHostFrameMs << " FPS\n"
                    << "GPU frame time (mean / p50 / p95): "
                    << mean(gpuFrameSamples) << " / "
                    << percentile(gpuFrameSamples, 0.50) << " / "
                    << percentile(gpuFrameSamples, 0.95) << " ms\n"
                    << "GPU pass means (ms):\n";
          for (size_t pass = 0; pass < kGpuFrameTimingIndex; ++pass) {
            std::cout << "  " << gpuPassName(pass, renderMode) << ": "
                      << mean(gpuPassSamples[pass]) << '\n';
          }
          std::cout << "GPU pass group means (ms):\n";
          for (size_t group = 0; group < kGpuPassGroupCount; ++group) {
            std::cout << "  " << kGpuPassGroupNames[group] << ": "
                      << mean(gpuPassGroupSamples[group]) << '\n';
          }
          std::cout << "CSV: " << csvPath.string() << '\n';
          running = false;
        }
      } else if (benchmark) {
        const PointRenderer::BenchmarkMetrics metrics =
            renderer.collectBenchmarkMetrics();
        if (!std::isfinite(metrics.gpuFrameTimeMs) ||
            metrics.gpuFrameTimeMs <= 0.0) {
          throw std::runtime_error(
              "Vulkan timestamp query returned an invalid GPU frame time.");
        }
        const double volumeLossPercent =
            100.0 * std::abs(metrics.estimatedFluidVolume -
                             initialEstimatedVolume) /
            initialEstimatedVolume;
        const double phaseFieldVolumeLossPercent =
            initialPhaseFieldVolume > std::numeric_limits<double>::epsilon()
                ? 100.0 * std::abs(metrics.phaseFieldVolume -
                                   initialPhaseFieldVolume) /
                      initialPhaseFieldVolume
                : std::numeric_limits<double>::quiet_NaN();
        const float cfl =
            metrics.maxSpeed * stepDt *
            static_cast<float>(renderer.gridResolution());
        const double hostWallTimeMs =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - stepStart)
                .count();
        // Energy per unit mass. The kinetic-energy loss is the share of the
        // potential energy released so far (E0 - PE) that is not kinetic
        // energy now, i.e. what damping, impacts and the projection removed;
        // NA until the fluid has released 0.1% of E0.
        const PointRenderer::ParticleEnergy energy =
            renderer.measureParticleEnergy();
        const double mechanicalEnergy = energy.kinetic + energy.potential;
        const double releasedEnergy =
            initialMechanicalEnergy - energy.potential;
        const double mechanicalEnergyLossPercent =
            100.0 * (initialMechanicalEnergy - mechanicalEnergy) /
            initialMechanicalEnergy;
        // Measured after host_wall_time_ms so the CPU-side metric does not
        // inflate the timing columns.
        const FluidVolumeEstimator::Result fluidVolume =
            renderer.measureFluidVolume(*fluidVolumeEstimator);
        const double fluidVolumeLossPercent =
            100.0 * std::abs(fluidVolume.volume - initialFluidVolume) /
            initialFluidVolume;
        maxFluidVolumeLossPercent =
            std::max(maxFluidVolumeLossPercent, fluidVolumeLossPercent);
        // Signed: negative while spray lifts the column tops.
        const double columnVolumeLossPercent =
            100.0 * (kAnalyticInitialFluidVolume - fluidVolume.columnVolume) /
            kAnalyticInitialFluidVolume;
        benchmarkCsv << (benchmarkStep + 1U) << ','
                     << benchmarkSimulatedTime << ',' << stepDt << ','
                     << metrics.maxSpeed << ',' << cfl << ','
                     << fluidVolume.volume << ',' << fluidVolumeLossPercent
                     << ',' << fluidVolume.meanFluidDensityRatio << ','
                     << fluidVolume.columnVolume << ','
                     << columnVolumeLossPercent << ','
                     << initialEstimatedVolume << ','
                     << metrics.estimatedFluidVolume << ','
                     << volumeLossPercent << ','
                     << metrics.phaseFieldVolume << ','
                     << phaseFieldVolumeLossPercent << ','
                     << metrics.gridDepositedParticleCount << ','
                     << metrics.gridDepositParticleDelta << ','
                     << metrics.fluidCellParticleCount << ','
                     << metrics.particlesInsideObstacles << ','
                     << metrics.gridMassVolume << ','
                     << metrics.uncappedFluidVolume << ','
                     << metrics.occupancyClippingLossPercent << ','
                     << metrics.saturatedFluidCellCount << ','
                     << metrics.preProjectionDivergenceRms << ','
                     << metrics.postProjectionDivergenceRms << ','
                     << metrics.divergenceReductionPercent << ','
                     << energy.kinetic << ',' << energy.potential << ','
                     << mechanicalEnergy << ',';
        if (releasedEnergy > 1.0e-3 * initialMechanicalEnergy) {
          benchmarkCsv << 100.0 * (releasedEnergy - energy.kinetic) /
                              releasedEnergy;
        } else {
          benchmarkCsv << "NA";
        }
        benchmarkCsv << ',' << mechanicalEnergyLossPercent << ','
                     << metrics.gpuFrameTimeMs << ',' << hostWallTimeMs;
        for (size_t pass = 0; pass < kGpuFrameTimingIndex; ++pass) {
          benchmarkCsv << ',' << metrics.gpuPassTimesMs[pass];
          gpuPassSamples[pass].push_back(metrics.gpuPassTimesMs[pass]);
        }
        for (size_t group = 0; group < kGpuPassGroupCount; ++group) {
          benchmarkCsv << ',' << metrics.gpuPassGroupTimesMs[group];
          gpuPassGroupSamples[group].push_back(
              metrics.gpuPassGroupTimesMs[group]);
        }
        writeBandwidthColumns(benchmarkCsv, trafficModel, count,
                              metrics.gpuFrameTimeMs,
                              metrics.gpuPassGroupTimesMs);
        for (const uint32_t sliceCount :
             metrics.verticalSliceParticleCounts) {
          benchmarkCsv << ',' << sliceCount;
        }
        writeValidationColumns(benchmarkCsv, validationStats);
        benchmarkCsv << '\n';
        benchmarkCsv.flush();
        if (!benchmarkCsv) {
          throw std::runtime_error("Failed while writing benchmark CSV: " +
                                   csvPath.string());
        }
        maxObservedCfl = std::max(maxObservedCfl, cfl);
        totalCfl += cfl;
        totalPreProjectionDivergenceRms +=
            metrics.preProjectionDivergenceRms;
        totalPostProjectionDivergenceRms +=
            metrics.postProjectionDivergenceRms;
        totalDivergenceReductionPercent +=
            metrics.divergenceReductionPercent;
        if (metrics.maxSpeed > 0.0F) {
          ++movingSteps;
        }
        maxVolumeErrorPercent =
            std::max(maxVolumeErrorPercent, volumeLossPercent);
        totalGpuFrameTimeMs += metrics.gpuFrameTimeMs;
        totalHostWallTimeMs += hostWallTimeMs;
        gpuFrameSamples.push_back(metrics.gpuFrameTimeMs);
        ++benchmarkStep;
        completedBenchmarkSteps = benchmarkStep;

        if (benchmarkVisible) {
          const char *renderModeText = renderModeName(renderMode);
          const std::wstring wideRenderMode(
              renderModeText, renderModeText + std::strlen(renderModeText));
          const std::wstring title =
              L"Dam-break benchmark | " + std::to_wstring(count) +
              L" particles | step " + std::to_wstring(benchmarkStep) +
              L"/" + std::to_wstring(benchmarkSteps) + L" | CFL " +
              std::to_wstring(cfl) + L" | " + wideRenderMode +
              L" | volume error est. " +
              std::to_wstring(volumeLossPercent) + L"%";
          SetWindowTextW(window, title.c_str());
        }

        if (metrics.maxSpeed > 0.0F) {
          benchmarkDt = cflTimeStep(metrics.maxSpeed, targetCfl,
                                    renderer.gridResolution());
        }
        if (benchmarkStep >= benchmarkSteps) {
          benchmarkCsv.flush();
          std::cout << "Dam-break benchmark complete\n"
                    << "Particles: " << count << '\n'
                    << "Method: " << simulationMethodName(simulationMethod)
                    << '\n'
                    << "Render mode: " << renderModeName(renderMode)
                    << '\n'
                    << "Steps: " << benchmarkSteps << '\n'
                    << "Target CFL: " << targetCfl << '\n'
                    << "Mean measured CFL: "
                    << totalCfl / benchmarkSteps << '\n'
                    << "Maximum measured CFL: " << maxObservedCfl << '\n'
                    << "Steps with nonzero particle speed: " << movingSteps
                    << '/' << benchmarkSteps << '\n'
                    << "Particle bounds: x=[" << metrics.minPosition[0]
                    << ", " << metrics.maxPosition[0] << "], y=["
                    << metrics.minPosition[1] << ", "
                    << metrics.maxPosition[1] << "], z=["
                    << metrics.minPosition[2] << ", "
                    << metrics.maxPosition[2] << "]\n"
                    << "Particle mean: x=" << metrics.meanPosition[0]
                    << ", y=" << metrics.meanPosition[1]
                    << ", z=" << metrics.meanPosition[2] << '\n'
                    << "Particle-density fluid volume V0 / final: "
                    << initialFluidVolume << " / " << fluidVolume.volume
                    << " (analytic " << kAnalyticInitialFluidVolume << ")\n"
                    << "Fluid volume loss final / max: "
                    << fluidVolumeLossPercent << "% / "
                    << maxFluidVolumeLossPercent << "%\n"
                    << "Final settled-layer bound: volume <= "
                    << fluidVolume.columnVolume << ", loss >= "
                    << columnVolumeLossPercent << "%\n"
                    << "Maximum occupied-cell volume error estimate: "
                    << maxVolumeErrorPercent << "%\n"
                    << "Final P2G deposited particles / delta: "
                    << metrics.gridDepositedParticleCount << " / "
                    << metrics.gridDepositParticleDelta << '\n'
                    << "Final particles inside obstacles: "
                    << metrics.particlesInsideObstacles << '\n'
                    << "Final grid-mass volume / uncapped fluid volume: "
                    << metrics.gridMassVolume << " / "
                    << metrics.uncappedFluidVolume << '\n'
                    << "Final occupancy clipping loss: "
                    << metrics.occupancyClippingLossPercent << "% ("
                    << metrics.saturatedFluidCellCount
                    << " saturated fluid cells)\n"
                    << "Mean fluid-cell RMS divergence "
                       "(before -> after projection): "
                    << totalPreProjectionDivergenceRms / benchmarkSteps
                    << " -> "
                    << totalPostProjectionDivergenceRms / benchmarkSteps
                    << '\n'
                    << "Mean divergence reduction: "
                    << totalDivergenceReductionPercent / benchmarkSteps
                    << "%\n"
                    << "Mean GPU frame time: "
                    << totalGpuFrameTimeMs / benchmarkSteps << " ms\n"
                    << "Mean host wall time: "
                    << totalHostWallTimeMs / benchmarkSteps << " ms\n"
                    << "GPU frame time (mean / p50 / p95): "
                    << mean(gpuFrameSamples) << " / "
                    << percentile(gpuFrameSamples, 0.50) << " / "
                    << percentile(gpuFrameSamples, 0.95) << " ms\n"
                    << "GPU pass means (ms):\n";
          for (size_t pass = 0; pass < kGpuFrameTimingIndex; ++pass) {
            const double passMean = mean(gpuPassSamples[pass]);
            if (passMean > 0.0) {
              std::cout << "  " << gpuPassName(pass, renderMode) << ": "
                        << passMean
                       << '\n';
            }
          }
          std::cout << "GPU pass group means (ms):\n";
          for (size_t group = 0; group < kGpuPassGroupCount; ++group) {
            std::cout << "  " << kGpuPassGroupNames[group] << ": "
                      << mean(gpuPassGroupSamples[group]) << '\n';
          }
          std::cout << "CSV: " << csvPath.string() << '\n';
          running = false;
        }
      }
      ++frames;
      const float elapsed = std::chrono::duration<float>(now - fpsStart).count();
      if (elapsed >= 1.0F) {
        const float fps = frames / elapsed;
        previewFps = fps;
        const char *renderModeText = renderModeName(renderMode);
        const std::wstring title =
            L"CG Vulkan Particle Preview | " + std::to_wstring(count) +
            L" particles | " + std::to_wstring(fps) + L" FPS | " +
            std::wstring(renderModeText,
                         renderModeText + std::strlen(renderModeText));
        SetWindowTextW(window, title.c_str());
        frames = 0;
        fpsStart = now;
      }
    }
    if (benchmarkCsv.is_open()) {
      if (sustainedPreviewBenchmark) {
        benchmarkCsv << "# skipped_out_of_date_frames="
                     << skippedPreviewFrames << '\n';
      }
      benchmarkCsv << "# " << renderer.memoryReport("vram_end_") << '\n';
      benchmarkCsv.flush();
    }
    if (benchmark) {
      std::cout << "GPU memory: " << renderer.memoryReport("") << '\n';
    }
  } catch (const std::exception &error) {
    finishValidation();
    if (window != nullptr) {
      const std::wstring message(error.what(),
                                 error.what() + std::strlen(error.what()));
      MessageBoxW(window, message.c_str(), L"Vulkan preview failed",
                  MB_ICONERROR | MB_OK);
    } else {
      std::cerr << "Benchmark failed: " << error.what() << '\n';
    }
    return 1;
  }
  // The renderer (and the Vulkan instance) is gone now, so the totals
  // include any messages from object destruction.
  finishValidation();
  if (window != nullptr) {
    DestroyWindow(window);
  }
  if (benchmark && completedBenchmarkSteps != benchmarkSteps) {
    std::cerr << "Benchmark stopped early after " << completedBenchmarkSteps
              << " of " << benchmarkSteps << " steps.\n";
    return 3;
  }
  return 0;
}
