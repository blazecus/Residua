#include "vk_pipelines.h"
#include "vk_descriptors.h"

#include <fstream>
#include <vector>

bool vkutil::load_shader_module(const char* filePath, VkDevice device, VkShaderModule* outShaderModule)
{
    // open the file with the cursor at the end, so its position is the file size
    std::ifstream file(filePath, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        return false;
    }
    size_t fileSize = (size_t)file.tellg();

    // spirv is read as uint32s
    std::vector<uint32_t> buffer(fileSize / sizeof(uint32_t));
    file.seekg(0);
    file.read((char*)buffer.data(), fileSize);
    file.close();

    VkShaderModuleCreateInfo createInfo = {};
    createInfo.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = buffer.size() * sizeof(uint32_t);
    createInfo.pCode    = buffer.data();

    VkShaderModule shaderModule;
    if (vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
        return false;
    }
    *outShaderModule = shaderModule;
    return true;
}

vkutil::ComputePipeline vkutil::create_compute_pipeline(VkDevice device, const char* spv_path,
                                                        std::initializer_list<VkDescriptorType> bindings,
                                                        uint32_t push_size)
{
    ComputePipeline pl;

    VkShaderModule mod;
    if (!load_shader_module(spv_path, device, &mod)) {
        fmt::print("Failed to load compute shader {}\n", spv_path);
        return pl;
    }

    DescriptorLayoutBuilder builder;
    uint32_t binding = 0;
    for (VkDescriptorType type : bindings)
        builder.add_binding(binding++, type);
    pl.desc_layout = builder.build(device, VK_SHADER_STAGE_COMPUTE_BIT);

    VkPushConstantRange pc { VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size };
    VkPipelineLayoutCreateInfo layout_info {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = 1,
        .pSetLayouts            = &pl.desc_layout,
        .pushConstantRangeCount = push_size > 0 ? 1u : 0u,
        .pPushConstantRanges    = push_size > 0 ? &pc : nullptr,
    };
    VK_CHECK(vkCreatePipelineLayout(device, &layout_info, nullptr, &pl.layout));

    VkComputePipelineCreateInfo info {
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = {
            .sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage  = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName  = "main",
        },
        .layout = pl.layout,
    };
    VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pl.pipeline));
    vkDestroyShaderModule(device, mod, nullptr);
    return pl;
}

void vkutil::destroy_compute_pipeline(VkDevice device, ComputePipeline& pl)
{
    vkDestroyPipeline(device, pl.pipeline, nullptr);
    vkDestroyPipelineLayout(device, pl.layout, nullptr);
    vkDestroyDescriptorSetLayout(device, pl.desc_layout, nullptr);
    pl = {};
}

void vkutil::ComputePipeline::dispatch(VkCommandBuffer cmd, VkDescriptorSet set,
                                       uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                                       const void* push_data, uint32_t push_size) const
{
    if (pipeline == VK_NULL_HANDLE) return;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    if (set != VK_NULL_HANDLE)
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    if (push_data && push_size > 0)
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
    vkCmdDispatch(cmd, groups_x, groups_y, groups_z);
}
