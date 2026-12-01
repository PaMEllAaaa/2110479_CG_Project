#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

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

// Reports Vulkan validation messages during the interactive renderer check.
VKAPI_ATTR VkBool32 VKAPI_CALL validationCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT *data, void *) {
  std::cerr << "[Vulkan validation] " << data->pMessage << '\n';
  (void)severity;
  return VK_FALSE;
}

struct Particle {
  std::array<float, 4> position;
  std::array<float, 4> velocity;
};
struct SimulationParameters {
  float dt, gravity, gridSpacing;
  int32_t gridX, gridY, gridZ;
  uint32_t frameCount, particleCount;
};

// Owns the Win32 Vulkan surface, swapchain, dynamic-rendering pipeline, and point buffer.
class PointRenderer {
public:
  ~PointRenderer() { cleanup(); }
  PointRenderer(const PointRenderer &) = delete;
  PointRenderer &operator=(const PointRenderer &) = delete;
  PointRenderer() = default;

  void initialize(HWND window, size_t particleCount) {
    window_ = window;
    particleCount_ = particleCount;
    createInstanceAndSurface();
    selectDevice();
    createDevice();
    createSwapchain();
    createSimulationBuffers();
    createSimulationPipelines();
    createPipeline();
    createCommandsAndSync();
  }

  void draw(float dt) {
    checkVk(vkWaitForFences(device_, 1, &frameFence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    auto &sim = *static_cast<SimulationParameters *>(mappedParameters_);
    sim.dt = std::clamp(dt, 1.0F / 500.0F, 1.0F / 30.0F);
    sim.frameCount++;
    uint32_t imageIndex = 0;
    VkResult acquired = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX,
                                               imageAvailable_, VK_NULL_HANDLE,
                                               &imageIndex);
    if (acquired == VK_ERROR_OUT_OF_DATE_KHR) return;
    if (acquired != VK_SUCCESS && acquired != VK_SUBOPTIMAL_KHR)
      checkVk(acquired, "vkAcquireNextImageKHR");

    checkVk(vkResetFences(device_, 1, &frameFence_), "vkResetFences");
    checkVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checkVk(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");

    // Makes the CPU-updated simulation parameters visible to the compute pass.
    VkBufferMemoryBarrier2 parameterBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    parameterBarrier.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT |
                                    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    parameterBarrier.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT |
                                     VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    parameterBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    parameterBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    parameterBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    parameterBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    parameterBarrier.buffer = parameterBuffer_;
    parameterBarrier.size = sizeof(SimulationParameters);
    VkBufferMemoryBarrier2 particleReuseBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    particleReuseBarrier.srcStageMask = parameterBarrier.srcStageMask;
    particleReuseBarrier.srcAccessMask = parameterBarrier.srcAccessMask;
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
    dispatchPass(commandBuffer_, passPipelines_[0], particleSet_, cellGroups); // Grid clear
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[1], particleSet_, particleGroups); // P2G
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[2], particleSet_, cellGroups); // Grid normalization
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[3], particleSet_, cellGroups); // Divergence
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[4], particleSet_, cellGroups); // Pressure clear
    computeBarrier(commandBuffer_);
    for (uint32_t iteration = 0; iteration < pressureIterations_; ++iteration) {
      const VkDescriptorSet set = (iteration & 1U) ? pressureSetB_ : particleSet_;
      dispatchPass(commandBuffer_, passPipelines_[5], set, cellGroups);
      computeBarrier(commandBuffer_);
    }
    const VkDescriptorSet finalPressure =
        (pressureIterations_ & 1U) ? pressureSetB_ : particleSet_;
    dispatchPass(commandBuffer_, passPipelines_[6], finalPressure, cellGroups); // Projection
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[7], particleSet_, particleGroups); // G2P
    computeBarrier(commandBuffer_);
    dispatchPass(commandBuffer_, passPipelines_[8], particleSet_, particleGroups); // Advection

    // Makes the final particle writes visible to the vertex shader reading the shared SSBO.
    VkMemoryBarrier2 computeToVertex{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    computeToVertex.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    computeToVertex.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    computeToVertex.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    computeToVertex.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo particleDependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    particleDependency.memoryBarrierCount = 1;
    particleDependency.pMemoryBarriers = &computeToVertex;
    vkCmdPipelineBarrier2(commandBuffer_, &particleDependency);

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

    VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    attachment.imageView = imageViews_[imageIndex];
    attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.clearValue.color = {{0.008F, 0.016F, 0.035F, 1.0F}};
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, extent_};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &attachment;
    vkCmdBeginRendering(commandBuffer_, &rendering);
    VkViewport viewport{0.0F, 0.0F, static_cast<float>(extent_.width),
                        static_cast<float>(extent_.height), 0.0F, 1.0F};
    VkRect2D scissor{{0, 0}, extent_};
    vkCmdSetViewport(commandBuffer_, 0, 1, &viewport);
    vkCmdSetScissor(commandBuffer_, 0, 1, &scissor);
    vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
    vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipelineLayout_, 0, 1, &particleSet_, 0, nullptr);
    vkCmdDraw(commandBuffer_, static_cast<uint32_t>(particleCount_), 1, 0, 0);
    vkCmdEndRendering(commandBuffer_);

    imageBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    imageBarrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    imageBarrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
    imageBarrier.dstAccessMask = VK_ACCESS_2_NONE;
    imageBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    imageBarrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier2(commandBuffer_, &imageDependency);
    imageLayouts_[imageIndex] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    checkVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");

    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = imageAvailable_;
    wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    command.commandBuffer = commandBuffer_;
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = renderFinished_[imageIndex];
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &wait;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &command;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signal;
    checkVk(vkQueueSubmit2(queue_, 1, &submit, frameFence_), "vkQueueSubmit2");
    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &renderFinished_[imageIndex];
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain_;
    present.pImageIndices = &imageIndex;
    VkResult result = vkQueuePresentKHR(queue_, &present);
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR && result != VK_ERROR_OUT_OF_DATE_KHR)
      checkVk(result, "vkQueuePresentKHR");
  }

private:
  uint32_t findMemoryType(uint32_t allowed, VkMemoryPropertyFlags required) {
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical_, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
      if ((allowed & (1U << i)) &&
          (memory.memoryTypes[i].propertyFlags & required) == required) return i;
    throw std::runtime_error("No compatible Vulkan memory type.");
  }

  void createInstanceAndSurface() {
    std::vector<const char *> extensions{VK_KHR_SURFACE_EXTENSION_NAME,
                                         VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
    uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> availableLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());
    const char *validationLayer = "VK_LAYER_KHRONOS_validation";
    const bool validationAvailable = std::any_of(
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
    VkWin32SurfaceCreateInfoKHR surfaceInfo{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    surfaceInfo.hinstance = GetModuleHandleW(nullptr);
    surfaceInfo.hwnd = window_;
    checkVk(vkCreateWin32SurfaceKHR(instance_, &surfaceInfo, nullptr, &surface_),
            "vkCreateWin32SurfaceKHR");
  }

  void selectDevice() {
    uint32_t count = 0;
    checkVk(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devices(count);
    checkVk(vkEnumeratePhysicalDevices(instance_, &count, devices.data()), "vkEnumeratePhysicalDevices");
    for (VkPhysicalDevice device : devices) {
      uint32_t families = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(device, &families, nullptr);
      std::vector<VkQueueFamilyProperties> properties(families);
      vkGetPhysicalDeviceQueueFamilyProperties(device, &families, properties.data());
      for (uint32_t i = 0; i < families; ++i) {
        VkBool32 canPresent = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface_, &canPresent);
        const VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if ((properties[i].queueFlags & required) == required && canPresent) {
          uint32_t extensionCount=0;
          vkEnumerateDeviceExtensionProperties(device,nullptr,&extensionCount,nullptr);
          std::vector<VkExtensionProperties> extensions(extensionCount);
          vkEnumerateDeviceExtensionProperties(device,nullptr,&extensionCount,extensions.data());
          const bool floatAtomicExtension=std::any_of(extensions.begin(),extensions.end(),[](const auto &e){
            return std::strcmp(e.extensionName,VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)==0;});
          VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
          VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
          f13.pNext=&atomic;
          VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
          f2.pNext = &f13;
          vkGetPhysicalDeviceFeatures2(device, &f2);
          if (f13.dynamicRendering && f13.synchronization2 && floatAtomicExtension &&
              atomic.shaderBufferFloat32AtomicAdd) {
            physical_ = device;
            queueFamily_ = i;
            return;
          }
        }
      }
    }
    throw std::runtime_error(
        "No Vulkan 1.3 graphics/present device supports dynamic rendering, "
        "synchronization2, and shaderBufferFloat32AtomicAdd.");
  }

  void createDevice() {
    const float priority = 1.0F;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamily_;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    atomic.shaderBufferFloat32AtomicAdd=VK_TRUE;
    VkPhysicalDeviceVulkan13Features features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    features.pNext=&atomic;
    features.dynamicRendering = VK_TRUE;
    features.synchronization2 = VK_TRUE;
    const char *extensions[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME,VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME};
    VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    info.pNext = &features;
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queueInfo;
    info.enabledExtensionCount = 2;
    info.ppEnabledExtensionNames = extensions;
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
    checkVk(vkBindBufferMemory(device_, buffer, memory, 0), "vkBindBufferMemory");
    checkVk(vkMapMemory(device_, memory, 0, VK_WHOLE_SIZE, 0, mapped), "vkMapMemory");
  }

  void createSimulationBuffers() {
    constexpr uint32_t resolution = 24;
    gridCellCount_ = resolution * resolution * resolution;
    const VkDeviceSize gridBytes = static_cast<VkDeviceSize>(gridCellCount_) * 16;
    const VkDeviceSize scalarBytes = static_cast<VkDeviceSize>(gridCellCount_) * sizeof(uint32_t);
    createMappedBuffer(particleCount_ * sizeof(Particle), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       particleBuffer_, particleMemory_, &mappedParticles_);
    auto *particles = static_cast<Particle *>(mappedParticles_);
    std::mt19937 random(2110479U);
    std::uniform_real_distribution<float> position(0.18F, 0.82F);
    std::uniform_real_distribution<float> velocity(-0.12F, 0.12F);
    for (size_t i = 0; i < particleCount_; ++i)
      particles[i] = {{position(random), position(random), position(random), 0.0F},
                      {velocity(random), velocity(random), velocity(random), 0.0F}};
    createMappedBuffer(sizeof(SimulationParameters), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                       parameterBuffer_, parameterMemory_, &mappedParameters_);
    *static_cast<SimulationParameters *>(mappedParameters_) =
        {1.0F / 144.0F, 9.8F, 1.0F / resolution,
         static_cast<int32_t>(resolution), static_cast<int32_t>(resolution),
         static_cast<int32_t>(resolution), 0U, static_cast<uint32_t>(particleCount_)};
    createMappedBuffer(gridBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, gridBuffer_, gridMemory_, &mappedGrid_);
    createMappedBuffer(scalarBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, countBuffer_, countMemory_, &mappedCounts_);
    createMappedBuffer(scalarBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cellTypeBuffer_, cellTypeMemory_, &mappedCellTypes_);
    createMappedBuffer(static_cast<VkDeviceSize>(gridCellCount_) * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       pressureABuffer_, pressureAMemory_, &mappedPressureA_);
    createMappedBuffer(static_cast<VkDeviceSize>(gridCellCount_) * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       pressureBBuffer_, pressureBMemory_, &mappedPressureB_);
    createMappedBuffer(static_cast<VkDeviceSize>(gridCellCount_) * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       divergenceBuffer_, divergenceMemory_, &mappedDivergence_);
  }

  void createSimulationPipelines() {
    std::array<VkDescriptorSetLayoutBinding, 8> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = i == 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                           : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = (i == 0) ? VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT
                                        : VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    setInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    setInfo.pBindings = bindings.data();
    checkVk(vkCreateDescriptorSetLayout(device_, &setInfo, nullptr, &descriptorLayout_), "vkCreateDescriptorSetLayout");
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &descriptorLayout_;
    checkVk(vkCreatePipelineLayout(device_, &layout, nullptr, &pipelineLayout_), "vkCreatePipelineLayout");
    computePipelineLayout_ = pipelineLayout_;

    std::array<VkDescriptorPoolSize, 2> poolSizes{{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 14},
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
        {cellTypeBuffer_,0,gridCellCount_*4}, {countBuffer_,0,gridCellCount_*4}};
    const VkDescriptorBufferInfo alternate[] = {
        base[0],base[1],base[2],base[4],base[3],base[5],base[6],base[7]};
    for (uint32_t setIndex=0; setIndex<2; ++setIndex) {
      VkWriteDescriptorSet writes[8]{};
      for (uint32_t i=0;i<8;++i) {
        writes[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; writes[i].dstSet=sets[setIndex];
        writes[i].dstBinding=i; writes[i].descriptorCount=1;
        writes[i].descriptorType=i==2?VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo=setIndex?&alternate[i]:&base[i];
      }
      vkUpdateDescriptorSets(device_,8,writes,0,nullptr);
    }
    const char *names[] = {"grid_clear.comp","p2g.comp","grid_normalize.comp",
      "divergence.comp","pressure_clear.comp","pressure_jacobi.comp",
      "velocity_projection.comp","g2p.comp","advection.comp"};
    passPipelines_.resize(9);
    for (size_t i=0;i<passPipelines_.size();++i) {
      const std::string path=std::string(CG_SHADER_DIR)+"/"+names[i]+".spv";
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
    VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline.pNext = &rendering;
    pipeline.stageCount = 2;
    pipeline.pStages = stages;
    pipeline.pVertexInputState = &input;
    pipeline.pInputAssemblyState = &assembly;
    pipeline.pViewportState = &viewport;
    pipeline.pRasterizationState = &raster;
    pipeline.pMultisampleState = &samples;
    pipeline.pColorBlendState = &blending;
    pipeline.pDynamicState = &dynamic;
    pipeline.layout = pipelineLayout_;
    pipeline.renderPass = VK_NULL_HANDLE;
    checkVk(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &pipeline, nullptr, &pipeline_), "vkCreateGraphicsPipelines");
    vkDestroyShaderModule(device_, fragment, nullptr);
    vkDestroyShaderModule(device_, vertex, nullptr);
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
    VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    checkVk(vkCreateSemaphore(device_, &semaphore, nullptr, &imageAvailable_), "vkCreateSemaphore");
    renderFinished_.resize(images_.size());
    for (auto &finished : renderFinished_)
      checkVk(vkCreateSemaphore(device_, &semaphore, nullptr, &finished), "vkCreateSemaphore");
    VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    checkVk(vkCreateFence(device_, &fence, nullptr, &frameFence_), "vkCreateFence");
  }

  void cleanup() noexcept {
    if (device_) vkDeviceWaitIdle(device_);
    if (device_ && frameFence_) vkDestroyFence(device_, frameFence_, nullptr);
    for (auto finished : renderFinished_)
      if (device_ && finished) vkDestroySemaphore(device_, finished, nullptr);
    if (device_ && imageAvailable_) vkDestroySemaphore(device_, imageAvailable_, nullptr);
    if (device_ && commandPool_) vkDestroyCommandPool(device_, commandPool_, nullptr);
    if (device_ && pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
    for (auto pass : passPipelines_) if (device_ && pass) vkDestroyPipeline(device_, pass, nullptr);
    if (device_ && descriptorPool_) vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
    if (device_ && pipelineLayout_) vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
    if (device_ && descriptorLayout_) vkDestroyDescriptorSetLayout(device_, descriptorLayout_, nullptr);
    if (device_ && mappedParticles_) vkUnmapMemory(device_, particleMemory_);
    if (device_ && mappedParameters_) vkUnmapMemory(device_, parameterMemory_);
    if (device_ && mappedGrid_) vkUnmapMemory(device_, gridMemory_);
    if (device_ && mappedCounts_) vkUnmapMemory(device_, countMemory_);
    if (device_ && mappedCellTypes_) vkUnmapMemory(device_, cellTypeMemory_);
    if (device_ && mappedPressureA_) vkUnmapMemory(device_, pressureAMemory_);
    if (device_ && mappedPressureB_) vkUnmapMemory(device_, pressureBMemory_);
    if (device_ && mappedDivergence_) vkUnmapMemory(device_, divergenceMemory_);
    if (device_ && particleBuffer_) vkDestroyBuffer(device_, particleBuffer_, nullptr);
    if (device_ && parameterBuffer_) vkDestroyBuffer(device_, parameterBuffer_, nullptr);
    if (device_ && gridBuffer_) vkDestroyBuffer(device_, gridBuffer_, nullptr);
    if (device_ && countBuffer_) vkDestroyBuffer(device_, countBuffer_, nullptr);
    if (device_ && cellTypeBuffer_) vkDestroyBuffer(device_, cellTypeBuffer_, nullptr);
    if (device_ && pressureABuffer_) vkDestroyBuffer(device_, pressureABuffer_, nullptr);
    if (device_ && pressureBBuffer_) vkDestroyBuffer(device_, pressureBBuffer_, nullptr);
    if (device_ && divergenceBuffer_) vkDestroyBuffer(device_, divergenceBuffer_, nullptr);
    if (device_ && particleMemory_) vkFreeMemory(device_, particleMemory_, nullptr);
    if (device_ && parameterMemory_) vkFreeMemory(device_, parameterMemory_, nullptr);
    if (device_ && gridMemory_) vkFreeMemory(device_, gridMemory_, nullptr);
    if (device_ && countMemory_) vkFreeMemory(device_, countMemory_, nullptr);
    if (device_ && cellTypeMemory_) vkFreeMemory(device_, cellTypeMemory_, nullptr);
    if (device_ && pressureAMemory_) vkFreeMemory(device_, pressureAMemory_, nullptr);
    if (device_ && pressureBMemory_) vkFreeMemory(device_, pressureBMemory_, nullptr);
    if (device_ && divergenceMemory_) vkFreeMemory(device_, divergenceMemory_, nullptr);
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
  size_t particleCount_ = 0;
  uint32_t gridCellCount_ = 0;
  uint32_t pressureIterations_ = 20;
  VkInstance instance_ = VK_NULL_HANDLE;
  VkSurfaceKHR surface_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t queueFamily_ = 0;
  VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
  VkFormat surfaceFormat_ = VK_FORMAT_UNDEFINED;
  VkExtent2D extent_{};
  std::vector<VkImage> images_;
  std::vector<VkImageView> imageViews_;
  std::vector<VkImageLayout> imageLayouts_;
  VkBuffer particleBuffer_ = VK_NULL_HANDLE;
  VkDeviceMemory particleMemory_ = VK_NULL_HANDLE;
  void *mappedParticles_ = nullptr;
  VkBuffer parameterBuffer_ = VK_NULL_HANDLE;
  VkDeviceMemory parameterMemory_ = VK_NULL_HANDLE;
  void *mappedParameters_ = nullptr;
  VkBuffer gridBuffer_=VK_NULL_HANDLE, countBuffer_=VK_NULL_HANDLE, cellTypeBuffer_=VK_NULL_HANDLE;
  VkBuffer pressureABuffer_=VK_NULL_HANDLE, pressureBBuffer_=VK_NULL_HANDLE, divergenceBuffer_=VK_NULL_HANDLE;
  VkDeviceMemory gridMemory_=VK_NULL_HANDLE, countMemory_=VK_NULL_HANDLE, cellTypeMemory_=VK_NULL_HANDLE;
  VkDeviceMemory pressureAMemory_=VK_NULL_HANDLE, pressureBMemory_=VK_NULL_HANDLE, divergenceMemory_=VK_NULL_HANDLE;
  void *mappedGrid_=nullptr, *mappedCounts_=nullptr, *mappedCellTypes_=nullptr;
  void *mappedPressureA_=nullptr, *mappedPressureB_=nullptr, *mappedDivergence_=nullptr;
  VkDescriptorSetLayout descriptorLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
  VkDescriptorSet particleSet_ = VK_NULL_HANDLE, pressureSetB_=VK_NULL_HANDLE;
  VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout computePipelineLayout_ = VK_NULL_HANDLE;
  std::vector<VkPipeline> passPipelines_;
  VkCommandPool commandPool_ = VK_NULL_HANDLE;
  VkCommandBuffer commandBuffer_ = VK_NULL_HANDLE;
  VkSemaphore imageAvailable_ = VK_NULL_HANDLE;
  std::vector<VkSemaphore> renderFinished_;
  VkFence frameFence_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
};

LRESULT CALLBACK windowProcedure(HWND window, UINT message, WPARAM wParam, LPARAM lParam) {
  if (message == WM_DESTROY) { PostQuitMessage(0); return 0; }
  return DefWindowProcW(window, message, wParam, lParam);
}

} // namespace

int main(int argc, char **argv) {
  size_t count = 50000;
  if (argc > 1) {
    try { count = std::stoull(argv[1]); }
    catch (...) { MessageBoxW(nullptr, L"Usage: cg_particle_preview [particle-count]", L"Invalid argument", MB_ICONERROR); return 2; }
  }
  if (count == 0 || count > 500000) { MessageBoxW(nullptr, L"Particle count must be 1..500000.", L"Invalid argument", MB_ICONERROR); return 2; }
  const wchar_t *className = L"CGVulkanPointPreview";
  HINSTANCE instance = GetModuleHandleW(nullptr);
  WNDCLASSW wc{};
  wc.lpfnWndProc = windowProcedure;
  wc.hInstance = instance;
  wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
  wc.lpszClassName = className;
  if (!RegisterClassW(&wc)) { MessageBoxW(nullptr, L"Could not register window class.", L"Vulkan Preview", MB_ICONERROR); return 1; }
  const DWORD windowStyle = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
  RECT windowRect{0, 0, 1920, 1080};
  AdjustWindowRect(&windowRect, windowStyle, FALSE);
  const int windowWidth = windowRect.right - windowRect.left;
  const int windowHeight = windowRect.bottom - windowRect.top;
  const int windowX = std::max(0, (GetSystemMetrics(SM_CXSCREEN) - windowWidth) / 2);
  const int windowY = std::max(0, (GetSystemMetrics(SM_CYSCREEN) - windowHeight) / 2);
  HWND window = CreateWindowExW(0, className, L"CG Vulkan Particle Preview",
      windowStyle, windowX, windowY, windowWidth, windowHeight,
      nullptr, nullptr, instance, nullptr);
  if (!window) { MessageBoxW(nullptr, L"Could not create preview window.", L"Vulkan Preview", MB_ICONERROR); return 1; }
  ShowWindow(window, SW_SHOWDEFAULT);

  try {
    PointRenderer renderer;
    renderer.initialize(window, count);
    auto previous = std::chrono::steady_clock::now();
    auto fpsStart = previous;
    uint32_t frames = 0;
    MSG message{};
    bool running = true;
    while (running) {
      while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
        if (message.message == WM_QUIT) { running = false; break; }
        TranslateMessage(&message);
        DispatchMessageW(&message);
      }
      if (!running) break;
      auto now = std::chrono::steady_clock::now();
      float dt = std::clamp(std::chrono::duration<float>(now - previous).count(), 0.0F, 0.05F);
      previous = now;
      renderer.draw(dt);
      ++frames;
      const float elapsed = std::chrono::duration<float>(now - fpsStart).count();
      if (elapsed >= 1.0F) {
        const float fps = frames / elapsed;
        const std::wstring title = L"CG Vulkan Particle Preview | " + std::to_wstring(count) +
                                   L" points | " + std::to_wstring(fps) + L" FPS | GPU FLIP prototype + Vulkan render";
        SetWindowTextW(window, title.c_str());
        frames = 0;
        fpsStart = now;
      }
    }
  } catch (const std::exception &error) {
    const std::wstring message(error.what(), error.what() + std::strlen(error.what()));
    MessageBoxW(window, message.c_str(), L"Vulkan preview failed", MB_ICONERROR | MB_OK);
    return 1;
  }
  DestroyWindow(window);
  return 0;
}
