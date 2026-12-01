#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Converts Vulkan failures into explicit exceptions instead of hiding them.
void checkVk(VkResult result, const char *operation) {
  if (result != VK_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with VkResult " +
                             std::to_string(static_cast<int>(result)));
  }
}

// Checks whether the requested validation layer is installed.
bool hasInstanceLayer(const char *requestedLayer) {
  uint32_t count = 0;
  checkVk(vkEnumerateInstanceLayerProperties(&count, nullptr),
          "vkEnumerateInstanceLayerProperties");

  std::vector<VkLayerProperties> layers(count);
  checkVk(vkEnumerateInstanceLayerProperties(&count, layers.data()),
          "vkEnumerateInstanceLayerProperties");

  return std::any_of(layers.begin(), layers.end(),
                     [requestedLayer](const VkLayerProperties &layer) {
                       return std::strcmp(layer.layerName, requestedLayer) == 0;
                     });
}

// Checks whether an instance extension is available from the Vulkan loader.
bool hasInstanceExtension(const char *requestedExtension) {
  uint32_t count = 0;
  checkVk(vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr),
          "vkEnumerateInstanceExtensionProperties");

  std::vector<VkExtensionProperties> extensions(count);
  checkVk(vkEnumerateInstanceExtensionProperties(nullptr, &count,
                                                 extensions.data()),
          "vkEnumerateInstanceExtensionProperties");

  return std::any_of(
      extensions.begin(), extensions.end(),
      [requestedExtension](const VkExtensionProperties &extension) {
        return std::strcmp(extension.extensionName, requestedExtension) == 0;
      });
}

// Prints Vulkan validation warnings and errors to stderr.
VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT *callbackData, void *) {
  const char *label = severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT
                          ? "ERROR"
                          : "WARNING";
  std::cerr << "[Vulkan validation " << label << "] " << callbackData->pMessage
            << '\n';
  return VK_FALSE;
}

// Configures which validation messages the debug callback receives.
VkDebugUtilsMessengerCreateInfoEXT makeDebugMessengerInfo() {
  VkDebugUtilsMessengerCreateInfoEXT info{
      VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
  info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
  info.pfnUserCallback = debugCallback;
  return info;
}

// Owns the Vulkan instance, selected compute device, queue, and command pool.
class VulkanContext {
public:
  explicit VulkanContext(bool enableValidation) {
    try {
      createInstance(enableValidation);
      selectPhysicalDevice();
      createDevice();
      createCommandPool();
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~VulkanContext() { cleanup(); }

  VulkanContext(const VulkanContext &) = delete;
  VulkanContext &operator=(const VulkanContext &) = delete;

  VkInstance instance() const { return instance_; }
  VkPhysicalDevice physicalDevice() const { return physicalDevice_; }
  VkDevice device() const { return device_; }
  VkQueue computeQueue() const { return computeQueue_; }
  uint32_t computeQueueFamily() const { return computeQueueFamily_; }
  VkCommandPool commandPool() const { return commandPool_; }
  const VkPhysicalDeviceProperties &properties() const { return properties_; }
  bool dynamicRenderingEnabled() const { return dynamicRenderingSupported_; }

private:
  // Creates a Vulkan 1.3 instance and optionally enables validation output.
  void createInstance(bool enableValidation) {
    uint32_t loaderVersion = VK_API_VERSION_1_0;
    const auto enumerateVersion =
        reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"));
    if (enumerateVersion != nullptr) {
      checkVk(enumerateVersion(&loaderVersion), "vkEnumerateInstanceVersion");
    }
    if (loaderVersion < VK_API_VERSION_1_3) {
      throw std::runtime_error("The Vulkan loader must support Vulkan 1.3.");
    }

    std::vector<const char *> layers;
    std::vector<const char *> extensions;
    VkDebugUtilsMessengerCreateInfoEXT debugInfo = makeDebugMessengerInfo();

    if (enableValidation) {
      if (!hasInstanceLayer("VK_LAYER_KHRONOS_validation")) {
        throw std::runtime_error(
            "VK_LAYER_KHRONOS_validation is unavailable. Install the "
            "Vulkan SDK or run with --no-validation explicitly.");
      }
      if (!hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        throw std::runtime_error(
            "VK_EXT_debug_utils is required when validation is enabled.");
      }
      layers.push_back("VK_LAYER_KHRONOS_validation");
      extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkApplicationInfo applicationInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    applicationInfo.pApplicationName = "CG Fluid Headless";
    applicationInfo.applicationVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
    applicationInfo.pEngineName = "CG Fluid";
    applicationInfo.engineVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
    applicationInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo createInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    createInfo.pApplicationInfo = &applicationInfo;
    createInfo.enabledLayerCount = static_cast<uint32_t>(layers.size());
    createInfo.ppEnabledLayerNames = layers.data();
    createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    createInfo.ppEnabledExtensionNames = extensions.data();
    createInfo.pNext = enableValidation ? &debugInfo : nullptr;

    checkVk(vkCreateInstance(&createInfo, nullptr, &instance_),
            "vkCreateInstance");

    if (enableValidation) {
      const auto createMessenger =
          reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
              vkGetInstanceProcAddr(instance_,
                                    "vkCreateDebugUtilsMessengerEXT"));
      if (createMessenger == nullptr) {
        throw std::runtime_error(
            "Could not load vkCreateDebugUtilsMessengerEXT.");
      }
      checkVk(createMessenger(instance_, &debugInfo, nullptr, &debugMessenger_),
              "vkCreateDebugUtilsMessengerEXT");
    }
  }

  // Prefers a discrete GPU and requires a Vulkan 1.3 compute queue.
  void selectPhysicalDevice() {
    uint32_t count = 0;
    checkVk(vkEnumeratePhysicalDevices(instance_, &count, nullptr),
            "vkEnumeratePhysicalDevices");
    if (count == 0) {
      throw std::runtime_error("No Vulkan physical devices were found.");
    }

    std::vector<VkPhysicalDevice> devices(count);
    checkVk(vkEnumeratePhysicalDevices(instance_, &count, devices.data()),
            "vkEnumeratePhysicalDevices");

    int bestDeviceScore = -1;
    for (VkPhysicalDevice candidate : devices) {
      VkPhysicalDeviceProperties candidateProperties{};
      vkGetPhysicalDeviceProperties(candidate, &candidateProperties);
      if (candidateProperties.apiVersion < VK_API_VERSION_1_3) {
        continue;
      }

      uint32_t queueCount = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(candidate, &queueCount, nullptr);
      std::vector<VkQueueFamilyProperties> queues(queueCount);
      vkGetPhysicalDeviceQueueFamilyProperties(candidate, &queueCount,
                                               queues.data());

      for (uint32_t family = 0; family < queueCount; ++family) {
        if ((queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) {
          continue;
        }

        VkPhysicalDeviceVulkan13Features features13{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features2{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features2.pNext = &features13;
        vkGetPhysicalDeviceFeatures2(candidate, &features2);
        if (features13.synchronization2 != VK_TRUE) {
          continue;
        }

        const int deviceScore = candidateProperties.deviceType ==
                                        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                                    ? 2
                                : candidateProperties.deviceType ==
                                        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
                                    ? 1
                                    : 0;
        if (deviceScore > bestDeviceScore) {
          bestDeviceScore = deviceScore;
          physicalDevice_ = candidate;
          computeQueueFamily_ = family;
          properties_ = candidateProperties;
          dynamicRenderingSupported_ = features13.dynamicRendering == VK_TRUE;
        }
        break;
      }
    }

    if (physicalDevice_ == VK_NULL_HANDLE) {
      throw std::runtime_error(
          "No Vulkan 1.3 device with a compute queue and synchronization2 "
          "support was found.");
    }
  }

  // Creates the logical device with synchronization2 enabled.
  void createDevice() {
    const float queuePriority = 1.0F;
    VkDeviceQueueCreateInfo queueInfo{
        VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = computeQueueFamily_;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &queuePriority;

    VkPhysicalDeviceVulkan13Features enabledFeatures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    enabledFeatures.synchronization2 = VK_TRUE;
    enabledFeatures.dynamicRendering =
        dynamicRenderingSupported_ ? VK_TRUE : VK_FALSE;

    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = &enabledFeatures;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;

    checkVk(vkCreateDevice(physicalDevice_, &deviceInfo, nullptr, &device_),
            "vkCreateDevice");
    vkGetDeviceQueue(device_, computeQueueFamily_, 0, &computeQueue_);
  }

  // Creates a command pool for recording compute commands.
  void createCommandPool() {
    VkCommandPoolCreateInfo poolInfo{
        VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = computeQueueFamily_;
    checkVk(vkCreateCommandPool(device_, &poolInfo, nullptr, &commandPool_),
            "vkCreateCommandPool");
  }

  // Releases Vulkan objects in dependency order.
  void cleanup() noexcept {
    if (device_ != VK_NULL_HANDLE) {
      vkDeviceWaitIdle(device_);
      if (commandPool_ != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, commandPool_, nullptr);
        commandPool_ = VK_NULL_HANDLE;
      }
      vkDestroyDevice(device_, nullptr);
      device_ = VK_NULL_HANDLE;
    }

    if (debugMessenger_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
      const auto destroyMessenger =
          reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
              vkGetInstanceProcAddr(instance_,
                                    "vkDestroyDebugUtilsMessengerEXT"));
      if (destroyMessenger != nullptr) {
        destroyMessenger(instance_, debugMessenger_, nullptr);
      }
      debugMessenger_ = VK_NULL_HANDLE;
    }

    if (instance_ != VK_NULL_HANDLE) {
      vkDestroyInstance(instance_, nullptr);
      instance_ = VK_NULL_HANDLE;
    }
  }

  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
  VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue computeQueue_ = VK_NULL_HANDLE;
  uint32_t computeQueueFamily_ = 0;
  VkCommandPool commandPool_ = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties properties_{};
  bool dynamicRenderingSupported_ = false;
};

// Allocates a host-visible storage buffer for the initial integration tests.
class StorageBuffer {
public:
  StorageBuffer(VkPhysicalDevice physicalDevice, VkDevice device,
                VkDeviceSize size)
      : device_(device) {
    if (size == 0) {
      throw std::invalid_argument("Storage buffer size must be positive.");
    }

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    checkVk(vkCreateBuffer(device_, &bufferInfo, nullptr, &buffer_),
            "vkCreateBuffer");

    try {
      VkMemoryRequirements requirements{};
      vkGetBufferMemoryRequirements(device_, buffer_, &requirements);

      VkPhysicalDeviceMemoryProperties memoryProperties{};
      vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);

      std::optional<uint32_t> memoryType;
      for (uint32_t index = 0; index < memoryProperties.memoryTypeCount;
           ++index) {
        const bool typeAllowed =
            (requirements.memoryTypeBits & (1U << index)) != 0;
        const VkMemoryPropertyFlags flags =
            memoryProperties.memoryTypes[index].propertyFlags;
        const VkMemoryPropertyFlags required =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (typeAllowed && (flags & required) == required) {
          memoryType = index;
          break;
        }
      }

      if (!memoryType.has_value()) {
        throw std::runtime_error(
            "No host-visible, coherent memory type supports the "
            "storage buffer.");
      }

      VkMemoryAllocateInfo allocationInfo{
          VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      allocationInfo.allocationSize = requirements.size;
      allocationInfo.memoryTypeIndex = *memoryType;
      checkVk(vkAllocateMemory(device_, &allocationInfo, nullptr, &memory_),
              "vkAllocateMemory");
      checkVk(vkBindBufferMemory(device_, buffer_, memory_, 0),
              "vkBindBufferMemory");
    } catch (...) {
      if (memory_ != VK_NULL_HANDLE) {
        vkFreeMemory(device_, memory_, nullptr);
        memory_ = VK_NULL_HANDLE;
      }
      vkDestroyBuffer(device_, buffer_, nullptr);
      buffer_ = VK_NULL_HANDLE;
      throw;
    }
  }

  ~StorageBuffer() {
    if (buffer_ != VK_NULL_HANDLE) {
      vkDestroyBuffer(device_, buffer_, nullptr);
    }
    if (memory_ != VK_NULL_HANDLE) {
      vkFreeMemory(device_, memory_, nullptr);
    }
  }

  StorageBuffer(const StorageBuffer &) = delete;
  StorageBuffer &operator=(const StorageBuffer &) = delete;

  VkBuffer handle() const { return buffer_; }

  // Maps coherent buffer memory for CPU-side initialization or readback.
  void *map() const {
    void *mapped = nullptr;
    checkVk(vkMapMemory(device_, memory_, 0, VK_WHOLE_SIZE, 0, &mapped),
            "vkMapMemory");
    return mapped;
  }

  // Ends a CPU mapping operation on the buffer memory.
  void unmap() const { vkUnmapMemory(device_, memory_); }

private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
};

// Loads and validates a compiled SPIR-V module from disk.
std::vector<uint32_t> readSpirv(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw std::runtime_error("Could not open SPIR-V file: " + path.string());
  }

  const std::streamsize byteCount = file.tellg();
  if (byteCount <= 0 ||
      byteCount % static_cast<std::streamsize>(sizeof(uint32_t)) != 0) {
    throw std::runtime_error("SPIR-V file has an invalid size: " +
                             path.string());
  }

  std::vector<uint32_t> code(static_cast<size_t>(byteCount) / sizeof(uint32_t));
  file.seekg(0);
  if (!file.read(reinterpret_cast<char *>(code.data()), byteCount)) {
    throw std::runtime_error("Could not read SPIR-V file: " + path.string());
  }
  if (code.front() != 0x07230203U) {
    throw std::runtime_error("File does not contain a SPIR-V module: " +
                             path.string());
  }
  return code;
}

// Builds a compute pipeline from SPIR-V and an explicit descriptor layout.
class ComputePipeline {
public:
  ComputePipeline(VkDevice device, const std::filesystem::path &spirvPath,
                  const std::vector<VkDescriptorSetLayoutBinding> &bindings)
      : device_(device) {
    std::vector<uint32_t> code = readSpirv(spirvPath);

    VkShaderModuleCreateInfo moduleInfo{
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    moduleInfo.codeSize = code.size() * sizeof(uint32_t);
    moduleInfo.pCode = code.data();

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    checkVk(vkCreateShaderModule(device_, &moduleInfo, nullptr, &shaderModule),
            "vkCreateShaderModule");

    try {
      VkDescriptorSetLayoutCreateInfo setLayoutInfo{
          VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
      setLayoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
      setLayoutInfo.pBindings = bindings.data();
      checkVk(vkCreateDescriptorSetLayout(device_, &setLayoutInfo, nullptr,
                                          &descriptorSetLayout_),
              "vkCreateDescriptorSetLayout");

      VkPipelineLayoutCreateInfo layoutInfo{
          VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
      layoutInfo.setLayoutCount = 1;
      layoutInfo.pSetLayouts = &descriptorSetLayout_;
      checkVk(vkCreatePipelineLayout(device_, &layoutInfo, nullptr,
                                     &pipelineLayout_),
              "vkCreatePipelineLayout");

      VkPipelineShaderStageCreateInfo stageInfo{
          VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
      stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
      stageInfo.module = shaderModule;
      stageInfo.pName = "main";

      VkComputePipelineCreateInfo pipelineInfo{
          VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      pipelineInfo.stage = stageInfo;
      pipelineInfo.layout = pipelineLayout_;
      checkVk(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1,
                                       &pipelineInfo, nullptr, &pipeline_),
              "vkCreateComputePipelines");
    } catch (...) {
      vkDestroyShaderModule(device_, shaderModule, nullptr);
      cleanup();
      throw;
    }

    vkDestroyShaderModule(device_, shaderModule, nullptr);
  }

  ~ComputePipeline() { cleanup(); }

  ComputePipeline(const ComputePipeline &) = delete;
  ComputePipeline &operator=(const ComputePipeline &) = delete;

  VkPipeline handle() const { return pipeline_; }
  VkPipelineLayout layout() const { return pipelineLayout_; }
  VkDescriptorSetLayout descriptorSetLayout() const {
    return descriptorSetLayout_;
  }

private:
  // Destroys pipeline objects in reverse creation order.
  void cleanup() noexcept {
    if (pipeline_ != VK_NULL_HANDLE) {
      vkDestroyPipeline(device_, pipeline_, nullptr);
      pipeline_ = VK_NULL_HANDLE;
    }
    if (pipelineLayout_ != VK_NULL_HANDLE) {
      vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
      pipelineLayout_ = VK_NULL_HANDLE;
    }
    if (descriptorSetLayout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(device_, descriptorSetLayout_, nullptr);
      descriptorSetLayout_ = VK_NULL_HANDLE;
    }
  }

  VkDevice device_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout descriptorSetLayout_ = VK_NULL_HANDLE;
  VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
};

// Associates one storage-buffer descriptor with a buffer resource.
void writeStorageBufferDescriptor(VkDevice device,
                                  VkDescriptorSet descriptorSet,
                                  uint32_t binding, VkBuffer buffer,
                                  VkDeviceSize range) {
  VkDescriptorBufferInfo bufferInfo{};
  bufferInfo.buffer = buffer;
  bufferInfo.offset = 0;
  bufferInfo.range = range;

  VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstSet = descriptorSet;
  write.dstBinding = binding;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  write.pBufferInfo = &bufferInfo;
  vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}

// Makes shader writes visible to later compute shader reads and writes.
void recordComputeWriteToReadBarrier(VkCommandBuffer commandBuffer) {
  VkMemoryBarrier2 memoryBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  memoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  memoryBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  memoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  memoryBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

  VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dependency.memoryBarrierCount = 1;
  dependency.pMemoryBarriers = &memoryBarrier;
  vkCmdPipelineBarrier2(commandBuffer, &dependency);
}

// Makes compute shader writes visible to a later CPU read.
void recordComputeToHostBarrier(VkCommandBuffer commandBuffer, VkBuffer buffer,
                                VkDeviceSize size) {
  VkBufferMemoryBarrier2 bufferBarrier{
      VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
  bufferBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  bufferBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  bufferBarrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  bufferBarrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  bufferBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  bufferBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  bufferBarrier.buffer = buffer;
  bufferBarrier.offset = 0;
  bufferBarrier.size = size;

  VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dependency.bufferMemoryBarrierCount = 1;
  dependency.pBufferMemoryBarriers = &bufferBarrier;
  vkCmdPipelineBarrier2(commandBuffer, &dependency);
}

// Records a compute pipeline bind, descriptor bind, and dispatch.
void recordComputeDispatch(VkCommandBuffer commandBuffer,
                           const ComputePipeline &pipeline,
                           VkDescriptorSet descriptorSet, uint32_t groupsX,
                           uint32_t groupsY = 1, uint32_t groupsZ = 1) {
  if (groupsX == 0 || groupsY == 0 || groupsZ == 0) {
    throw std::invalid_argument(
        "Compute dispatch dimensions must be positive.");
  }

  vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeline.handle());
  vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                          pipeline.layout(), 0, 1, &descriptorSet, 0, nullptr);
  vkCmdDispatch(commandBuffer, groupsX, groupsY, groupsZ);
}

// Runs a tiny GPU dispatch to verify buffer, descriptor, pipeline, and sync
// setup.
void runDescriptorSetupSmokeTest(const VulkanContext &context) {
  constexpr VkDeviceSize bufferSize = sizeof(uint32_t) * 4;
  StorageBuffer buffer(context.physicalDevice(), context.device(), bufferSize);
  auto *initialValues = static_cast<uint32_t *>(buffer.map());
  std::fill(initialValues, initialValues + 4, 0U);
  buffer.unmap();

  VkDescriptorSetLayoutBinding binding{};
  binding.binding = 0;
  binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  binding.descriptorCount = 1;
  binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

  const std::vector<VkDescriptorSetLayoutBinding> bindings{binding};
  ComputePipeline pipeline(context.device(), CG_SMOKE_SHADER_PATH, bindings);

  VkDescriptorPoolSize poolSize{};
  poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  poolSize.descriptorCount = 1;

  VkDescriptorPoolCreateInfo poolInfo{
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  poolInfo.maxSets = 1;
  poolInfo.poolSizeCount = 1;
  poolInfo.pPoolSizes = &poolSize;
  VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
  checkVk(vkCreateDescriptorPool(context.device(), &poolInfo, nullptr,
                                 &descriptorPool),
          "vkCreateDescriptorPool");

  VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
  try {
    VkDescriptorSetAllocateInfo allocateInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocateInfo.descriptorPool = descriptorPool;
    allocateInfo.descriptorSetCount = 1;
    const VkDescriptorSetLayout descriptorSetLayout =
        pipeline.descriptorSetLayout();
    allocateInfo.pSetLayouts = &descriptorSetLayout;

    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    checkVk(vkAllocateDescriptorSets(context.device(), &allocateInfo,
                                     &descriptorSet),
            "vkAllocateDescriptorSets");
    writeStorageBufferDescriptor(context.device(), descriptorSet, 0,
                                 buffer.handle(), bufferSize);

    VkCommandBufferAllocateInfo commandAllocateInfo{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    commandAllocateInfo.commandPool = context.commandPool();
    commandAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandAllocateInfo.commandBufferCount = 1;
    checkVk(vkAllocateCommandBuffers(context.device(), &commandAllocateInfo,
                                     &commandBuffer),
            "vkAllocateCommandBuffers");

    VkCommandBufferBeginInfo beginInfo{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checkVk(vkBeginCommandBuffer(commandBuffer, &beginInfo),
            "vkBeginCommandBuffer");
    recordComputeDispatch(commandBuffer, pipeline, descriptorSet, 1);
    recordComputeToHostBarrier(commandBuffer, buffer.handle(), bufferSize);
    checkVk(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");

    VkCommandBufferSubmitInfo commandSubmitInfo{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    commandSubmitInfo.commandBuffer = commandBuffer;

    VkSubmitInfo2 submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &commandSubmitInfo;
    checkVk(
        vkQueueSubmit2(context.computeQueue(), 1, &submitInfo, VK_NULL_HANDLE),
        "vkQueueSubmit2");
    checkVk(vkQueueWaitIdle(context.computeQueue()), "vkQueueWaitIdle");

    const auto *resultValues = static_cast<const uint32_t *>(buffer.map());
    const uint32_t result = resultValues[0];
    buffer.unmap();
    if (result != 42U) {
      throw std::runtime_error("Compute smoke test returned " +
                               std::to_string(result) + " instead of 42.");
    }
  } catch (...) {
    if (commandBuffer != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(context.device(), context.commandPool(), 1,
                           &commandBuffer);
    }
    vkDestroyDescriptorPool(context.device(), descriptorPool, nullptr);
    throw;
  }

  vkFreeCommandBuffers(context.device(), context.commandPool(), 1,
                       &commandBuffer);
  vkDestroyDescriptorPool(context.device(), descriptorPool, nullptr);
}

// Executes the GPU particle advection pass, validates its result, and times it.
void runParticleAdvectionCheck(const VulkanContext &context) {
  constexpr uint32_t particleCount = 50000;
  constexpr uint32_t simulationSteps = 120;
  constexpr uint32_t localSize = 256;
  constexpr float dt = 0.01F;
  constexpr float gravity = 9.8F;
  constexpr VkDeviceSize particleBytes =
      static_cast<VkDeviceSize>(particleCount) * 2U * 4U * sizeof(float);

  struct alignas(16) GpuParticle {
    std::array<float, 4> position;
    std::array<float, 4> velocity;
  };
  struct SimulationParameters {
    uint32_t count;
    float step;
    float gravity;
    float padding;
  };

  StorageBuffer particles(context.physicalDevice(), context.device(),
                          particleBytes);
  StorageBuffer parameters(context.physicalDevice(), context.device(),
                           sizeof(SimulationParameters));
  auto *initialParticles = static_cast<GpuParticle *>(particles.map());
  for (uint32_t index = 0; index < particleCount; ++index) {
    const float x = 0.35F + 0.3F * static_cast<float>(index % 100U) / 99.0F;
    const float z =
        0.35F + 0.3F * static_cast<float>((index / 100U) % 100U) / 99.0F;
    initialParticles[index] = {{x, 0.8F, z, 0.0F}, {0.1F, 0.0F, 0.0F, 0.0F}};
  }
  particles.unmap();
  auto *parameterData = static_cast<SimulationParameters *>(parameters.map());
  *parameterData = {particleCount, dt, gravity, 0.0F};
  parameters.unmap();

  std::vector<VkDescriptorSetLayoutBinding> bindings(2);
  for (uint32_t binding = 0; binding < bindings.size(); ++binding) {
    bindings[binding].binding = binding;
    bindings[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[binding].descriptorCount = 1;
    bindings[binding].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  ComputePipeline pipeline(context.device(), CG_PARTICLE_SHADER_PATH, bindings);

  VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
  VkDescriptorPoolCreateInfo poolInfo{
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  poolInfo.maxSets = 1;
  poolInfo.poolSizeCount = 1;
  poolInfo.pPoolSizes = &poolSize;
  VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
  checkVk(vkCreateDescriptorPool(context.device(), &poolInfo, nullptr,
                                 &descriptorPool),
          "vkCreateDescriptorPool");

  VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
  try {
    VkDescriptorSetAllocateInfo allocateInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocateInfo.descriptorPool = descriptorPool;
    allocateInfo.descriptorSetCount = 1;
    const VkDescriptorSetLayout layout = pipeline.descriptorSetLayout();
    allocateInfo.pSetLayouts = &layout;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    checkVk(vkAllocateDescriptorSets(context.device(), &allocateInfo,
                                     &descriptorSet),
            "vkAllocateDescriptorSets");
    writeStorageBufferDescriptor(context.device(), descriptorSet, 0,
                                 particles.handle(), particleBytes);
    writeStorageBufferDescriptor(context.device(), descriptorSet, 1,
                                 parameters.handle(),
                                 sizeof(SimulationParameters));

    VkCommandBufferAllocateInfo commandAllocateInfo{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    commandAllocateInfo.commandPool = context.commandPool();
    commandAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandAllocateInfo.commandBufferCount = 1;
    checkVk(vkAllocateCommandBuffers(context.device(), &commandAllocateInfo,
                                     &commandBuffer),
            "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo beginInfo{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checkVk(vkBeginCommandBuffer(commandBuffer, &beginInfo),
            "vkBeginCommandBuffer");

    const uint32_t groups = (particleCount + localSize - 1U) / localSize;
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < simulationSteps; ++step) {
      recordComputeDispatch(commandBuffer, pipeline, descriptorSet, groups);
      if (step + 1U < simulationSteps) {
        recordComputeWriteToReadBarrier(commandBuffer);
      }
    }
    recordComputeToHostBarrier(commandBuffer, particles.handle(),
                               particleBytes);
    checkVk(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");

    VkCommandBufferSubmitInfo commandSubmitInfo{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    commandSubmitInfo.commandBuffer = commandBuffer;
    VkSubmitInfo2 submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &commandSubmitInfo;
    checkVk(
        vkQueueSubmit2(context.computeQueue(), 1, &submitInfo, VK_NULL_HANDLE),
        "vkQueueSubmit2");
    checkVk(vkQueueWaitIdle(context.computeQueue()), "vkQueueWaitIdle");
    const double elapsedMs = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();

    const auto *result = static_cast<const GpuParticle *>(particles.map());
    float expectedY = 0.8F;
    float expectedVy = 0.0F;
    for (uint32_t step = 0; step < simulationSteps; ++step) {
      expectedVy -= gravity * dt;
      expectedY += expectedVy * dt;
      if (expectedY < 0.0F) {
        expectedY = 0.0F;
        expectedVy = std::abs(expectedVy);
      } else if (expectedY > 1.0F) {
        expectedY = 1.0F;
        expectedVy = -std::abs(expectedVy);
      }
    }
    const bool finite = std::isfinite(result[0].position[1]) &&
                        std::isfinite(result[0].velocity[1]);
    const float actualY = result[0].position[1];
    const float actualVy = result[0].velocity[1];
    const float yError = std::abs(actualY - expectedY);
    const float velocityError = std::abs(actualVy - expectedVy);
    const bool bounded = std::all_of(
        result, result + particleCount, [](const GpuParticle &particle) {
          return particle.position[0] >= 0.0F && particle.position[0] <= 1.0F &&
                 particle.position[1] >= 0.0F && particle.position[1] <= 1.0F &&
                 particle.position[2] >= 0.0F && particle.position[2] <= 1.0F;
        });
    particles.unmap();
    if (!finite || !bounded || yError > 2.0e-4F || velocityError > 2.0e-4F) {
      throw std::runtime_error("GPU particle advection did not match the CPU "
                               "reference (position-y " +
                               std::to_string(actualY) + " vs " +
                               std::to_string(expectedY) + ", velocity-y " +
                               std::to_string(actualVy) + " vs " +
                               std::to_string(expectedVy) + ").");
    }

    std::cout << "GPU particle advection check: passed (" << particleCount
              << " particles, " << simulationSteps << " steps)\n"
              << "CPU-reference max error (sample particle): position-y="
              << yError << ", velocity-y=" << velocityError << '\n'
              << "Advection batch: " << elapsedMs << " ms, "
              << elapsedMs / simulationSteps << " ms/step, "
              << (static_cast<double>(particleCount) * simulationSteps /
                  (elapsedMs * 1000.0))
              << " Mparticles/s\n";
  } catch (...) {
    if (commandBuffer != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(context.device(), context.commandPool(), 1,
                           &commandBuffer);
    }
    vkDestroyDescriptorPool(context.device(), descriptorPool, nullptr);
    throw;
  }
  vkFreeCommandBuffers(context.device(), context.commandPool(), 1,
                       &commandBuffer);
  vkDestroyDescriptorPool(context.device(), descriptorPool, nullptr);
}

} // namespace

int main(int argc, char **argv) {
  bool enableValidation = true;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--no-validation") {
      enableValidation = false;
    } else if (argument == "--help") {
      std::cout << "Usage: cg_fluid_headless [--no-validation]\n";
      return 0;
    } else {
      std::cerr << "Unknown argument: " << argument << '\n';
      return 2;
    }
  }

  try {
    VulkanContext context(enableValidation);
    runDescriptorSetupSmokeTest(context);
    runParticleAdvectionCheck(context);

    std::cout << "Vulkan 1.3 headless setup ready\n"
              << "Device: " << context.properties().deviceName << '\n'
              << "Compute queue family: " << context.computeQueueFamily()
              << '\n'
              << "Synchronization2: enabled\n"
              << "Dynamic rendering: "
              << (context.dynamicRenderingEnabled() ? "enabled"
                                                    : "not supported")
              << '\n'
              << "Validation: "
              << (enableValidation ? "enabled" : "disabled explicitly") << '\n'
              << "Storage buffer, descriptor, compute pipeline, dispatch, "
                 "and readback smoke test: passed (42)\n"
              << "The interactive GPU fluid preview is built as "
                 "cg_particle_preview.\n";
    return 0;
  } catch (const std::exception &exception) {
    std::cerr << "Fatal: " << exception.what() << '\n';
    return 1;
  }
}
