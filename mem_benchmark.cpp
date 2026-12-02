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
#include <unordered_set>

// Benchmark settings
constexpr uint32_t WORKGROUP_COUNT = 4096;
constexpr uint32_t DEFAULT_LOCAL_SIZE = 256;

// Two device-local buffers of this size each are allocated. The default
// 2 GB fits in an 8 GB VRAM card and is large enough to saturate the memory
// bus, so the number measured is the bus, not the latency of small transfers.
constexpr uint32_t DEFAULT_BUFFER_MB = 2048;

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

// Report the descriptor-set bindings a SPIR-V binary declares. OpDecorate
// (opcode 71) has the layout [targetId, decoration, literals...];
// SpvDecorationBinding is 33 (see spirv.h) and its single literal is the
// binding number. The benchmark uses this to verify the shader matches the
// requested mode, so a mismatched shader/mode pair fails with a message
// instead of silently counting the wrong number of bytes.
std::unordered_set<uint32_t> inspectShaderBindings(
    const std::vector<uint32_t>& code)
{
    std::unordered_set<uint32_t> bindings;

    for (size_t i = 5; i < code.size(); i++)   // skip the 5-word header
    {
        uint32_t wordCount = code[i] >> 16;
        uint32_t opcode = code[i] & 0xFFFF;

        if (wordCount == 0)
            break;

        if (opcode == 71 /* SpvOpDecorate */ && wordCount >= 4 &&
            code[i + 2] == 33 /* SpvDecorationBinding */)
        {
            bindings.insert(code[i + 3]);
        }

        i += wordCount - 1;
    }

    return bindings;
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
    VkBuffer bufferA = VK_NULL_HANDLE;
    VkDeviceMemory bufferAMemory = VK_NULL_HANDLE;
    VkBuffer bufferB = VK_NULL_HANDLE;
    VkDeviceMemory bufferBMemory = VK_NULL_HANDLE;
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
        //   ./mem_benchmark [gpuIndex] [shader.spv] [mode] [bufferSizeMB]
        //                   [localSize] [workgroupCount] [repeats]
        //
        // Defaults are GPU #0, mem_copy.comp.spv, copy, 2048 MB, 256 threads,
        // 4096 workgroups, 1 repeat. The three modes and their shaders:
        //   copy   mem_copy.comp.spv   full read + full write of the buffer
        //   read   mem_read.comp.spv   full read, one uint result per thread
        //   write  mem_write.comp.spv  full write only
        //
        // GB/s counts (bytes read + bytes written) / time. A copy at 250 GB/s
        // moves 250 GB of raw data; the bus carries that as 125 GB read +
        // 125 GB write. The shader/mode pair must match (the program checks
        // the shader's declared bindings) or the byte count is wrong.
        //
        // repeats > 1 runs back-to-back dispatches; the first runs while the
        // memory clock is still ramping from idle, so a single run
        // under-reports the sustained rate. Use e.g.
        //   ./mem_benchmark 0 mem_copy.comp.spv copy 2048 256 4096 6
        uint32_t gpuIndex = 0;

        if (argc > 1)
            gpuIndex = static_cast<uint32_t>(std::stoi(argv[1]));

        const char* shaderPath =
            argc > 2 ? argv[2] : "mem_copy.comp.spv";

        std::string mode = argc > 3 ? argv[3] : "copy";

        uint32_t bufferMB =
            argc > 4 ? static_cast<uint32_t>(std::stoul(argv[4]))
                     : DEFAULT_BUFFER_MB;

        uint32_t localSize =
            argc > 5 ? static_cast<uint32_t>(std::stoi(argv[5]))
                     : DEFAULT_LOCAL_SIZE;

        uint32_t workgroupCount =
            argc > 6 ? static_cast<uint32_t>(std::stoul(argv[6]))
                     : WORKGROUP_COUNT;

        uint32_t repeats =
            argc > 7 ? static_cast<uint32_t>(std::stoul(argv[7])) : 1;

        bool isCopy = mode == "copy";
        bool isRead = mode == "read";
        bool isWrite = mode == "write";

        if (!isCopy && !isRead && !isWrite)
            throw std::runtime_error("mode must be 'copy', 'read' or 'write'");

        if (bufferMB == 0 || localSize == 0 || workgroupCount == 0 ||
            repeats == 0)
            throw std::runtime_error(
                "bufferSizeMB, localSize, workgroupCount and repeats must be > 0");

        const VkDeviceSize bufferSize =
            static_cast<VkDeviceSize>(bufferMB) << 20;
        const uint32_t invocationCount = localSize * workgroupCount;

        // Byte accounting per dispatch.
        //   copy:  one full read + one full write
        //   read:  one full read + one uint result store per thread
        //   write: one full write
        VkDeviceSize readBytes = 0;
        VkDeviceSize writeBytes = 0;

        if (isCopy)
        {
            readBytes = bufferSize;
            writeBytes = bufferSize;
        }
        else if (isRead)
        {
            readBytes = bufferSize;
            writeBytes = static_cast<VkDeviceSize>(invocationCount) * 4;
        }
        else
        {
            writeBytes = bufferSize;
        }

        const double totalBytesPerDispatch =
            static_cast<double>(readBytes + writeBytes);

        // Create Vulkan instance.
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "Memory Benchmark";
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

        // The benchmark always allocates two full-size device-local buffers
        // (binding 0 and binding 1), whatever the mode. Check they fit.
        VkPhysicalDeviceMemoryProperties memoryProperties{};
        vkGetPhysicalDeviceMemoryProperties(
            physicalDevice, &memoryProperties);

        double deviceLocalBytes = 0.0;

        for (uint32_t h = 0; h < memoryProperties.memoryHeapCount; h++)
        {
            if (memoryProperties.memoryHeaps[h].flags &
                VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            {
                deviceLocalBytes +=
                    static_cast<double>(memoryProperties.memoryHeaps[h].size);
            }
        }

        std::cout << "Device-local heap: " << std::fixed
                  << std::setprecision(2)
                  << deviceLocalBytes / 1073741824.0 << " GB\n";

        if (2.0 * static_cast<double>(bufferSize) > deviceLocalBytes)
            throw std::runtime_error(
                std::to_string(bufferMB) +
                " MB x 2 device-local buffers do not fit in the device-local"
                " heap; reduce the buffer size");

        if (bufferSize > properties.limits.maxStorageBufferRange)
            throw std::runtime_error("Buffer exceeds GPU storage limit");

        if (isRead &&
            bufferSize < static_cast<VkDeviceSize>(invocationCount) * 4)
            throw std::runtime_error(
                "mode 'read' stores one uint per thread, but the buffer is"
                " smaller than invocationCount x 4; reduce localSize x"
                " workgroupCount or increase the buffer size");

        // Load the shader early: its declared bindings decide whether it
        // matches the requested mode.
        auto shaderCode = loadShader(shaderPath);

        std::unordered_set<uint32_t> bindings =
            inspectShaderBindings(shaderCode);

        // Binding convention: copy and read both use bindings {0,1}
        // (0 = read source, 1 = write destination / per-thread result),
        // write uses only {1}. Match the declared set *exactly*, so a
        // wrongly paired shader fails with a message instead of silently
        // counting the wrong number of bytes (e.g. a copy shader run in
        // write mode moves 2x the reported traffic). Note the copy and read
        // shaders both declare {0,1}, which no binding check can tell apart;
        // the shader name printed in the output is the guard for that pair.
        std::unordered_set<uint32_t> expected;
        expected.insert(1);

        if (isCopy || isRead)
            expected.insert(0);

        if (bindings != expected)
        {
            std::string declared;

            for (uint32_t binding : bindings)
                declared += (declared.empty() ? "" : ", ") +
                            std::to_string(binding);

            throw std::runtime_error(
                "shader declares bindings { " + declared +
                " } but mode '" + mode + "' needs exactly { " +
                (isCopy || isRead ? "0, 1" : "1") +
                " }; pass the matching shader (mem_copy.comp.spv,"
                " mem_read.comp.spv or mem_write.comp.spv)");
        }

        // The binding check cannot tell mem_copy from mem_read (both declare
        // {0,1}), so also require the file name to carry the mode. Without
        // this, running the copy shader in read mode reports ~half the real
        // bus rate and the read shader in copy mode reports ~double it —
        // above the datasheet peak, which is how you can spot it today.
        std::string shaderFile(shaderPath);
        size_t slash = shaderFile.find_last_of('/');
        std::string shaderName =
            slash == std::string::npos ? shaderFile
                                       : shaderFile.substr(slash + 1);

        if (shaderName.find(mode) == std::string::npos)
            throw std::runtime_error(
                "mode '" + mode + "' does not match shader file '" +
                shaderName + "'; the file name must contain the mode"
                " (mem_copy.comp.spv, mem_read.comp.spv or"
                " mem_write.comp.spv)");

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

        // Create logical device (no features needed: all three modes are
        // plain storage-buffer traffic).
        float priority = 1.0f;

        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = queueFamily;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;

        VkDeviceCreateInfo deviceInfo{};
        deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &queueInfo;

        check(vkCreateDevice(
                  physicalDevice, &deviceInfo, nullptr, &device),
              "vkCreateDevice");

        VkQueue queue;
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        // Two full-size device-local buffers: binding 0 is the read source
        // (copy/read modes), binding 1 is the write destination in every
        // mode (the small per-thread result buffer in read mode).
        const auto createDeviceLocalBuffer = [&](VkBuffer* buffer,
                                                 VkDeviceMemory* bufferMemory)
        {
            VkBufferCreateInfo bufferInfo{};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.size = bufferSize;
            bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            check(vkCreateBuffer(device, &bufferInfo, nullptr, buffer),
                  "vkCreateBuffer");

            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device, *buffer, &requirements);

            VkMemoryAllocateInfo allocation{};
            allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocation.allocationSize = requirements.size;
            allocation.memoryTypeIndex = findMemoryType(
                physicalDevice,
                requirements.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

            check(vkAllocateMemory(device, &allocation, nullptr, bufferMemory),
                  "vkAllocateMemory");

            check(vkBindBufferMemory(device, *buffer, *bufferMemory, 0),
                  "vkBindBufferMemory");
        };

        createDeviceLocalBuffer(&bufferA, &bufferAMemory);
        createDeviceLocalBuffer(&bufferB, &bufferBMemory);

        // Descriptor set layout: two storage buffers. A shader that uses only
        // binding 0 (write mode) simply ignores the other.
        VkDescriptorSetLayoutBinding layoutBinding[2] = {};

        for (uint32_t i = 0; i < 2; i++)
        {
            layoutBinding[i].binding = i;
            layoutBinding[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            layoutBinding[i].descriptorCount = 1;
            layoutBinding[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo descriptorInfo{};
        descriptorInfo.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        descriptorInfo.bindingCount = 2;
        descriptorInfo.pBindings = layoutBinding;

        check(vkCreateDescriptorSetLayout(
                  device, &descriptorInfo, nullptr, &descriptorLayout),
              "vkCreateDescriptorSetLayout");

        // Pipeline layout: descriptor set only (no push constants; the loop
        // length is the runtime buffer size).
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType =
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &descriptorLayout;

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
        poolSize.descriptorCount = 2;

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

        VkDescriptorBufferInfo descriptorBuffers[2] = {};
        descriptorBuffers[0].buffer = bufferA;
        descriptorBuffers[0].offset = 0;
        descriptorBuffers[0].range = bufferSize;
        descriptorBuffers[1].buffer = bufferB;
        descriptorBuffers[1].offset = 0;
        descriptorBuffers[1].range = bufferSize;

        VkWriteDescriptorSet writes[2] = {};

        for (uint32_t i = 0; i < 2; i++)
        {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = descriptorSet;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &descriptorBuffers[i];
        }

        vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);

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

        // Back-to-back dispatches. The first one runs while the memory clock
        // is still ramping up from idle; later ones show the sustained rate.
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

        std::vector<double> elapsedSeconds(repeats);
        std::vector<double> runGbps(repeats);

        for (uint32_t run = 0; run < repeats; run++)
        {
            uint64_t ticks = timestamps[2 * run + 1] - timestamps[2 * run];

            if (timestampBits < 64)
                ticks &= (1ULL << timestampBits) - 1;

            elapsedSeconds[run] =
                static_cast<double>(ticks) *
                properties.limits.timestampPeriod / 1.0e9;

            runGbps[run] =
                elapsedSeconds[run] > 0.0
                    ? totalBytesPerDispatch / elapsedSeconds[run] / 1.0e9
                    : 0.0;
        }

        uint32_t bestRun = static_cast<uint32_t>(
            std::max_element(runGbps.begin(), runGbps.end()) -
            runGbps.begin());

        std::vector<double> sortedGbps = runGbps;
        std::sort(sortedGbps.begin(), sortedGbps.end());
        double medianGbps = sortedGbps[sortedGbps.size() / 2];

        double meanGbps = 0.0;
        for (double value : runGbps)
            meanGbps += value;
        meanGbps /= runGbps.size();

        std::cout << "\n========== MEMORY BENCHMARK ==========\n";
        std::cout << "GPU: " << properties.deviceName << "\n";
        std::cout << "Shader: " << shaderPath << "\n";
        std::cout << "Mode: " << mode << "\n";
        std::cout << "Buffer size: " << bufferMB << " MB x 2 (device local)\n";
        std::cout << "Local size: " << localSize << "\n";
        std::cout << "Workgroups: " << workgroupCount << "\n";
        std::cout << "Invocations: " << invocationCount << "\n";
        std::cout << "Bytes moved/dispatch: " << std::setprecision(0)
                  << totalBytesPerDispatch << " (read "
                  << readBytes << " + write " << writeBytes << ")\n";

        if (repeats > 1)
        {
            std::cout << "Runs: " << repeats << "\n";

            for (uint32_t run = 0; run < repeats; run++)
            {
                std::cout << "  run " << run + 1 << ": "
                          << std::fixed << std::setprecision(3)
                          << elapsedSeconds[run] * 1000.0 << " ms  "
                          << runGbps[run] << " GB/s\n";
            }
        }

        std::cout << "Elapsed GPU time: "
                  << std::fixed << std::setprecision(3)
                  << elapsedSeconds[bestRun] * 1000.0 << " ms (best of "
                  << repeats << ")\n";
        std::cout << "Bandwidth: "
                  << std::setprecision(3) << runGbps[bestRun]
                  << " GB/s\n";

        if (repeats > 1)
        {
            std::cout << "Best / median / mean: "
                      << std::setprecision(3) << runGbps[bestRun] << " / "
                      << medianGbps << " / " << meanGbps << " GB/s\n";
        }

        std::cout << "========================================\n";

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
        vkDestroyBuffer(device, bufferA, nullptr);
        vkFreeMemory(device, bufferAMemory, nullptr);
        vkDestroyBuffer(device, bufferB, nullptr);
        vkFreeMemory(device, bufferBMemory, nullptr);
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
            if (bufferA) vkDestroyBuffer(device, bufferA, nullptr);
            if (bufferAMemory) vkFreeMemory(device, bufferAMemory, nullptr);
            if (bufferB) vkDestroyBuffer(device, bufferB, nullptr);
            if (bufferBMemory) vkFreeMemory(device, bufferBMemory, nullptr);

            vkDestroyDevice(device, nullptr);
        }

        if (instance != VK_NULL_HANDLE)
            vkDestroyInstance(instance, nullptr);

        return 1;
    }
}
