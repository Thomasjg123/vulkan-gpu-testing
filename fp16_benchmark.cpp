#include <vulkan/vulkan.h>

#include <iostream>
#include <vector>
#include <fstream>
#include <iomanip>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <algorithm>
#include <string>
#include <cstring>

// Benchmark settings
constexpr uint32_t WORKGROUP_COUNT = 4096;
constexpr uint32_t ITERATIONS = 4096;

// Defaults match fp16.comp (scalar float16_t, 8 FMAs per iteration).
// Override on the command line for other shaders, e.g. fp16_packed.comp.
constexpr uint32_t DEFAULT_LOCAL_SIZE = 256;
constexpr double DEFAULT_FMAS_PER_ITERATION = 8.0;

void check(VkResult result, const char* operation)
{
    if (result != VK_SUCCESS)
        throw std::runtime_error(
            std::string(operation) + " failed: " +
            std::to_string(result));
}

std::vector<uint32_t> loadShader(const char* filename)
{
    std::ifstream file(filename, std::ios::binary | std::ios::ate);

    if (!file)
        throw std::runtime_error(std::string("Could not open ") + filename);

    size_t size = static_cast<size_t>(file.tellg());

    if (size == 0 || size % 4 != 0)
        throw std::runtime_error("Invalid SPIR-V file size");

    std::vector<uint32_t> code(size / 4);

    file.seekg(0);
    file.read(reinterpret_cast<char*>(code.data()), size);

    return code;
}

// Report which optional floating point capabilities a SPIR-V binary
// declares. OpCapability (opcode 17) is a two-word instruction whose second
// word is the capability: 9 and 10 are SpvCapabilityFloat16 and
// SpvCapabilityFloat64 (see spirv.h); 5116-5118 are the BFloat16*KHR
// capabilities added by SPV_KHR_bfloat16 (ratified 2025, not in the local
// spirv.h, which predates it). The driver refuses to build a pipeline for a
// shader that declares a capability the device lacks, so checking this up
// front lets the benchmark skip cleanly instead of failing at pipeline
// creation with a driver error.
struct ShaderCapabilities
{
    bool float16 = false;
    bool float64 = false;
    bool bfloat16 = false;
};

ShaderCapabilities inspectShader(const std::vector<uint32_t>& code)
{
    ShaderCapabilities caps{};

    for (size_t i = 5; i < code.size(); i++)   // skip the 5-word header
    {
        uint32_t wordCount = code[i] >> 16;
        uint32_t opcode = code[i] & 0xFFFF;

        if (wordCount == 0)
            break;

        if (opcode == 17 /* SpvOpCapability */ &&
            wordCount >= 2 && i + 2 <= code.size())
        {
            switch (code[i + 1])
            {
            case 9:                            // SpvCapabilityFloat16
                caps.float16 = true;
                break;
            case 10:                           // SpvCapabilityFloat64
                caps.float64 = true;
                break;
            case 5116:                         // BFloat16TypeKHR
            case 5117:                         // BFloat16DotProductKHR
            case 5118:                         // BFloat16CooperativeMatrixKHR
                caps.bfloat16 = true;
                break;
            default:
                break;
            }
        }

        i += wordCount - 1;
    }

    return caps;
}

uint32_t findMemoryType(
    VkPhysicalDevice physicalDevice,
    uint32_t typeBits,
    VkMemoryPropertyFlags properties)
{
    VkPhysicalDeviceMemoryProperties memory{};

    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memory);

    for (uint32_t i = 0; i < memory.memoryTypeCount; i++)
    {
        if ((typeBits & (1u << i)) &&
            (memory.memoryTypes[i].propertyFlags & properties) == properties)
        {
            return i;
        }
    }

    throw std::runtime_error("No suitable Vulkan memory type found");
}

int main(int argc, char** argv)
{
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory bufferMemory = VK_NULL_HANDLE;
    VkShaderModule shaderModule = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    try
    {
        // Usage:
        //   ./fp16_benchmark [gpuIndex] [shader.spv] [fmasPerIteration] [localSize]
        //                    [workgroupCount] [iterations] [repeats]
        //
        // Defaults are GPU #3, fp16.comp.spv, 8 FMAs, 256 threads, which match
        // the baseline fp16.comp. For the packed shader use:
        //   ./fp16_benchmark 0 fp16_packed.comp.spv 64 256
        // For the FP32 baseline:
        //   ./fp16_benchmark 0 fp32.comp.spv 8 256
        // For the high-ILP FP32 shader (32 chains, measures the ALU ceiling):
        //   ./fp16_benchmark 0 fp32_opt.comp.spv 32 256
        // For the FP64 baseline (exits 0 with a message on GPUs that lack
        // shaderFloat64, which most consumer cards do):
        //   ./fp16_benchmark 0 fp64.comp.spv 8 256
        //
        // repeats > 1 runs several back-to-back dispatches and reports the best
        // one. The first dispatch wakes the GPU from its idle clock, so a
        // single run under-reports the card's sustained peak; use e.g.
        //   ./fp16_benchmark 0 fp16_packed.comp.spv 64 256 4096 4096 6
        uint32_t gpuIndex = 3;

        if (argc > 1)
            gpuIndex = static_cast<uint32_t>(std::stoi(argv[1]));

        const char* shaderPath =
            argc > 2 ? argv[2] : "fp16.comp.spv";

        double fmasPerIteration =
            argc > 3 ? std::stod(argv[3]) : DEFAULT_FMAS_PER_ITERATION;

        uint32_t localSize =
            argc > 4 ? static_cast<uint32_t>(std::stoi(argv[4]))
                     : DEFAULT_LOCAL_SIZE;

        uint32_t workgroupCount =
            argc > 5 ? static_cast<uint32_t>(std::stoul(argv[5]))
                     : WORKGROUP_COUNT;

        uint32_t iterations =
            argc > 6 ? static_cast<uint32_t>(std::stoul(argv[6]))
                     : ITERATIONS;

        uint32_t repeats =
            argc > 7 ? static_cast<uint32_t>(std::stoul(argv[7])) : 1;

        if (workgroupCount == 0 || iterations == 0 || repeats == 0)
            throw std::runtime_error("workgroupCount, iterations and repeats must be > 0");

        // Create Vulkan instance.
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "FP16 Benchmark";
        appInfo.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo instanceInfo{};
        instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        instanceInfo.pApplicationInfo = &appInfo;

        check(vkCreateInstance(&instanceInfo, nullptr, &instance),
              "vkCreateInstance");

        // Enumerate GPUs.
        uint32_t gpuCount = 0;
        check(vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr),
              "vkEnumeratePhysicalDevices");

        if (gpuCount == 0 || gpuIndex >= gpuCount)
            throw std::runtime_error("GPU index does not exist");

        std::vector<VkPhysicalDevice> gpus(gpuCount);

        check(vkEnumeratePhysicalDevices(
                  instance, &gpuCount, gpus.data()),
              "vkEnumeratePhysicalDevices");

        VkPhysicalDevice physicalDevice = gpus[gpuIndex];

        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physicalDevice, &properties);

        std::cout << "\nSelected GPU #" << gpuIndex << "\n";
        std::cout << "Name: " << properties.deviceName << "\n";

        // Query which floating point widths the device can do in shaders.
        // FP32 is mandatory in Vulkan, so only FP16, FP64 and BF16 need
        // checking. FP16 is a Vulkan 1.2 feature (queried through the
        // features2 chain); FP64 is a core feature; BF16 is the
        // VK_KHR_shader_bfloat16 device extension (Vulkan 1.4.311), which the
        // installed headers predate, so it is checked by extension name. The
        // benchmark runs whatever shader it is given; each feature is enabled
        // only when the device has it.
        VkPhysicalDeviceShaderFloat16Int8Features supported16{};
        supported16.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

        VkPhysicalDeviceFeatures2 supported{};
        supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        supported.pNext = &supported16;

        vkGetPhysicalDeviceFeatures2(physicalDevice, &supported);

        bool fp16Supported = supported16.shaderFloat16;
        bool fp64Supported = supported.features.shaderFloat64;

        bool bf16Supported = false;
        uint32_t extensionCount = 0;

        if (vkEnumerateDeviceExtensionProperties(
                physicalDevice, nullptr, &extensionCount, nullptr)
                == VK_SUCCESS &&
            extensionCount > 0)
        {
            std::vector<VkExtensionProperties> extensions(extensionCount);

            vkEnumerateDeviceExtensionProperties(
                physicalDevice, nullptr, &extensionCount, extensions.data());

            for (const auto& extension : extensions)
            {
                if (std::strcmp(extension.extensionName,
                                "VK_KHR_shader_bfloat16") == 0)
                {
                    bf16Supported = true;
                    break;
                }
            }
        }

        std::cout << "FP16 arithmetic: "
                  << (fp16Supported ? "Supported" : "not supported") << "\n";
        std::cout << "FP64 arithmetic: "
                  << (fp64Supported ? "Supported" : "not supported") << "\n";
        std::cout << "BF16 arithmetic: "
                  << (bf16Supported ? "Supported" : "not supported") << "\n";

        // Load the shader early: its declared capabilities decide whether
        // this GPU can run it at all.
        auto shaderCode = loadShader(shaderPath);

        ShaderCapabilities caps = inspectShader(shaderCode);

        if (caps.float16 && !fp16Supported)
        {
            std::cout << "This shader requires FP16, which this GPU does not"
                      << " support. Nothing to measure; skipping.\n";
            vkDestroyInstance(instance, nullptr);
            return 0;
        }

        if (caps.float64 && !fp64Supported)
        {
            std::cout << "This shader requires FP64, which this GPU does not"
                      << " support. Nothing to measure; skipping.\n";
            vkDestroyInstance(instance, nullptr);
            return 0;
        }

        if (caps.bfloat16 && !bf16Supported)
        {
            std::cout << "This shader requires BF16, which this GPU does not"
                      << " support. Nothing to measure; skipping.\n";
            vkDestroyInstance(instance, nullptr);
            return 0;
        }

        // Find a compute queue that supports timestamps.
        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(
            physicalDevice, &queueFamilyCount, nullptr);

        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);

        vkGetPhysicalDeviceQueueFamilyProperties(
            physicalDevice, &queueFamilyCount, queueFamilies.data());

        uint32_t queueFamily = UINT32_MAX;

        for (uint32_t i = 0; i < queueFamilyCount; i++)
        {
            if ((queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
                queueFamilies[i].queueCount > 0 &&
                queueFamilies[i].timestampValidBits > 0)
            {
                queueFamily = i;
                break;
            }
        }

        if (queueFamily == UINT32_MAX)
            throw std::runtime_error("No timestamp-capable compute queue found");

        uint32_t timestampBits =
            queueFamilies[queueFamily].timestampValidBits;

        // Create logical device, with FP16/FP64 enabled when the device has them.
        float priority = 1.0f;

        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = queueFamily;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;

        VkPhysicalDeviceShaderFloat16Int8Features enableFp16{};
        enableFp16.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        enableFp16.shaderFloat16 = fp16Supported ? VK_TRUE : VK_FALSE;

        VkPhysicalDeviceFeatures enableCore{};
        enableCore.shaderFloat64 = fp64Supported ? VK_TRUE : VK_FALSE;

        VkDeviceCreateInfo deviceInfo{};
        deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceInfo.pNext = &enableFp16;
        deviceInfo.pEnabledFeatures = &enableCore;
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &queueInfo;

        check(vkCreateDevice(
                  physicalDevice, &deviceInfo, nullptr, &device),
              "vkCreateDevice");

        VkQueue queue;
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        // Allocate result buffer.
        const uint32_t invocationCount =
            localSize * workgroupCount;

        const VkDeviceSize bufferSize =
            static_cast<VkDeviceSize>(invocationCount) * sizeof(float);

        if (bufferSize > properties.limits.maxStorageBufferRange)
            throw std::runtime_error("Result buffer exceeds GPU storage limit");

        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = bufferSize;
        bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        check(vkCreateBuffer(device, &bufferInfo, nullptr, &buffer),
              "vkCreateBuffer");

        VkMemoryRequirements memoryRequirements{};
        vkGetBufferMemoryRequirements(device, buffer, &memoryRequirements);

        VkMemoryAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocation.allocationSize = memoryRequirements.size;
        allocation.memoryTypeIndex = findMemoryType(
            physicalDevice,
            memoryRequirements.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        check(vkAllocateMemory(device, &allocation, nullptr, &bufferMemory),
              "vkAllocateMemory");

        check(vkBindBufferMemory(device, buffer, bufferMemory, 0),
              "vkBindBufferMemory");

        // Descriptor set layout: one storage buffer.
        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo descriptorInfo{};
        descriptorInfo.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        descriptorInfo.bindingCount = 1;
        descriptorInfo.pBindings = &binding;

        check(vkCreateDescriptorSetLayout(
                  device, &descriptorInfo, nullptr, &descriptorLayout),
              "vkCreateDescriptorSetLayout");

        // Pipeline layout: descriptor set + 4-byte push constant.
        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushRange.offset = 0;
        pushRange.size = sizeof(uint32_t);

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType =
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &descriptorLayout;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &pushRange;

        check(vkCreatePipelineLayout(
                  device, &pipelineLayoutInfo, nullptr, &pipelineLayout),
              "vkCreatePipelineLayout");

        VkShaderModuleCreateInfo shaderInfo{};
        shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        shaderInfo.codeSize = shaderCode.size() * sizeof(uint32_t);
        shaderInfo.pCode = shaderCode.data();

        check(vkCreateShaderModule(
                  device, &shaderInfo, nullptr, &shaderModule),
              "vkCreateShaderModule");

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = shaderModule;
        stage.pName = "main";

        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = stage;
        pipelineInfo.layout = pipelineLayout;

        check(vkCreateComputePipelines(
                  device, VK_NULL_HANDLE, 1, &pipelineInfo,
                  nullptr, &pipeline),
              "vkCreateComputePipelines");

        // Descriptor pool and descriptor set.
        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = 1;

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;

        check(vkCreateDescriptorPool(
                  device, &poolInfo, nullptr, &descriptorPool),
              "vkCreateDescriptorPool");

        VkDescriptorSetAllocateInfo setAllocation{};
        setAllocation.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        setAllocation.descriptorPool = descriptorPool;
        setAllocation.descriptorSetCount = 1;
        setAllocation.pSetLayouts = &descriptorLayout;

        VkDescriptorSet descriptorSet;
        check(vkAllocateDescriptorSets(
                  device, &setAllocation, &descriptorSet),
              "vkAllocateDescriptorSets");

        VkDescriptorBufferInfo descriptorBuffer{};
        descriptorBuffer.buffer = buffer;
        descriptorBuffer.offset = 0;
        descriptorBuffer.range = bufferSize;

        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = descriptorSet;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &descriptorBuffer;

        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

        // Timestamp query pool: two timestamps per timed dispatch.
        VkQueryPoolCreateInfo queryInfo{};
        queryInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queryInfo.queryCount = 2 * repeats;

        check(vkCreateQueryPool(device, &queryInfo, nullptr, &queryPool),
              "vkCreateQueryPool");

        // Command pool and command buffer.
        VkCommandPoolCreateInfo commandPoolInfo{};
        commandPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        commandPoolInfo.queueFamilyIndex = queueFamily;

        check(vkCreateCommandPool(
                  device, &commandPoolInfo, nullptr, &commandPool),
              "vkCreateCommandPool");

        VkCommandBufferAllocateInfo commandAllocation{};
        commandAllocation.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commandAllocation.commandPool = commandPool;
        commandAllocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandAllocation.commandBufferCount = 1;

        VkCommandBuffer commandBuffer;
        check(vkAllocateCommandBuffers(
                  device, &commandAllocation, &commandBuffer),
              "vkAllocateCommandBuffers");

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        check(vkBeginCommandBuffer(commandBuffer, &beginInfo),
              "vkBeginCommandBuffer");

        vkCmdResetQueryPool(commandBuffer, queryPool, 0, 2 * repeats);

        vkCmdBindPipeline(
            commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

        vkCmdBindDescriptorSets(
            commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
            pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);

        vkCmdPushConstants(
            commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
            0, sizeof(iterations), &iterations);

        // Back-to-back dispatches. The first one runs while the GPU is still
        // ramping up from its idle clock; later ones show the sustained rate.
        for (uint32_t run = 0; run < repeats; run++)
        {
            // BOTTOM_OF_PIPE for the start marker too: it is only written
            // once all prior commands have finished, so each pair brackets
            // exactly one dispatch (TOP_OF_PIPE markers would all land at the
            // front of the queue and measure cumulative time).
            vkCmdWriteTimestamp(
                commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                queryPool, 2 * run);

            vkCmdDispatch(
                commandBuffer, workgroupCount, 1, 1);

            vkCmdWriteTimestamp(
                commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                queryPool, 2 * run + 1);
        }

        check(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

        check(vkCreateFence(device, &fenceInfo, nullptr, &fence),
              "vkCreateFence");

        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commandBuffer;

        check(vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit");

        check(vkWaitForFences(
                  device, 1, &fence, VK_TRUE, UINT64_MAX),
              "vkWaitForFences");

        // Read GPU timestamps.
        std::vector<uint64_t> timestamps(2 * repeats, 0);

        check(vkGetQueryPoolResults(
                  device, queryPool, 0, 2 * repeats,
                  timestamps.size() * sizeof(uint64_t), timestamps.data(),
                  sizeof(uint64_t),
                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
              "vkGetQueryPoolResults");

        // fmasPerIteration counts scalar FMAs per thread per iteration.
        // Each FMA counts as two floating-point operations.
        const double totalFlops =
            static_cast<double>(invocationCount) *
            iterations * fmasPerIteration * 2.0;

        std::vector<double> elapsedSeconds(repeats);
        std::vector<double> runTflops(repeats);

        for (uint32_t run = 0; run < repeats; run++)
        {
            uint64_t ticks = timestamps[2 * run + 1] - timestamps[2 * run];

            if (timestampBits < 64)
                ticks &= (1ULL << timestampBits) - 1;

            elapsedSeconds[run] =
                static_cast<double>(ticks) *
                properties.limits.timestampPeriod / 1.0e9;

            runTflops[run] =
                elapsedSeconds[run] > 0.0
                    ? totalFlops / elapsedSeconds[run] / 1.0e12
                    : 0.0;
        }

        uint32_t bestRun = static_cast<uint32_t>(
            std::max_element(runTflops.begin(), runTflops.end()) -
            runTflops.begin());

        std::vector<double> sortedTflops = runTflops;
        std::sort(sortedTflops.begin(), sortedTflops.end());
        double medianTflops = sortedTflops[sortedTflops.size() / 2];

        double meanTflops = 0.0;
        for (double value : runTflops)
            meanTflops += value;
        meanTflops /= runTflops.size();

        std::cout << "\n========== FMA BENCHMARK ==========\n";
        std::cout << "GPU: " << properties.deviceName << "\n";
        std::cout << "Shader: " << shaderPath << "\n";
        std::cout << "Local size: " << localSize << "\n";
        std::cout << "Workgroups: " << workgroupCount << "\n";
        std::cout << "FMAs/iter/thread: " << fmasPerIteration << "\n";
        std::cout << "Invocations: " << invocationCount << "\n";
        std::cout << "Iterations: " << iterations << "\n";

        if (repeats > 1)
        {
            std::cout << "Runs: " << repeats << "\n";

            for (uint32_t run = 0; run < repeats; run++)
            {
                std::cout << "  run " << run + 1 << ": "
                          << std::fixed << std::setprecision(3)
                          << elapsedSeconds[run] * 1000.0 << " ms  "
                          << runTflops[run] << " TFLOPS\n";
            }
        }

        std::cout << "Elapsed GPU time: "
                  << std::fixed << std::setprecision(3)
                  << elapsedSeconds[bestRun] * 1000.0 << " ms (best of "
                  << repeats << ")\n";
        std::cout << "Total operations: "
                  << std::setprecision(0) << totalFlops << "\n";
        std::cout << "Performance: "
                  << std::setprecision(3) << runTflops[bestRun]
                  << " TFLOPS\n";

        if (repeats > 1)
        {
            std::cout << "Best / median / mean: "
                      << std::setprecision(3) << runTflops[bestRun] << " / "
                      << medianTflops << " / " << meanTflops << " TFLOPS\n";
        }

        std::cout << "====================================\n";

        vkDeviceWaitIdle(device);

        // Clean up Vulkan resources.
        vkDestroyFence(device, fence, nullptr);
        vkDestroyCommandPool(device, commandPool, nullptr);
        vkDestroyQueryPool(device, queryPool, nullptr);
        vkDestroyDescriptorPool(device, descriptorPool, nullptr);
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyShaderModule(device, shaderModule, nullptr);
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptorLayout, nullptr);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, bufferMemory, nullptr);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "\nERROR: " << error.what() << "\n";

        if (device != VK_NULL_HANDLE)
        {
            vkDeviceWaitIdle(device);

            if (fence) vkDestroyFence(device, fence, nullptr);
            if (commandPool) vkDestroyCommandPool(device, commandPool, nullptr);
            if (queryPool) vkDestroyQueryPool(device, queryPool, nullptr);
            if (descriptorPool) vkDestroyDescriptorPool(device, descriptorPool, nullptr);
            if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
            if (shaderModule) vkDestroyShaderModule(device, shaderModule, nullptr);
            if (pipelineLayout) vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
            if (descriptorLayout) vkDestroyDescriptorSetLayout(device, descriptorLayout, nullptr);
            if (buffer) vkDestroyBuffer(device, buffer, nullptr);
            if (bufferMemory) vkFreeMemory(device, bufferMemory, nullptr);

            vkDestroyDevice(device, nullptr);
        }

        if (instance != VK_NULL_HANDLE)
            vkDestroyInstance(instance, nullptr);

        return 1;
    }
}

