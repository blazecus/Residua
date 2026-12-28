#pragma once

#include "vk_types.h"
#include <initializer_list>

namespace vkutil {

bool load_shader_module(const char* filePath, VkDevice device, VkShaderModule* outShaderModule);

// A compute shader with its descriptor set layout (set 0) and pipeline layout.
struct ComputePipeline {
    VkPipeline            pipeline    { VK_NULL_HANDLE };
    VkPipelineLayout      layout      { VK_NULL_HANDLE };
    VkDescriptorSetLayout desc_layout { VK_NULL_HANDLE };

    // Bind the pipeline and its descriptor set, push constants (if any), and dispatch.
    void dispatch(VkCommandBuffer cmd, VkDescriptorSet set,
                  uint32_t groups_x, uint32_t groups_y = 1, uint32_t groups_z = 1,
                  const void* push_data = nullptr, uint32_t push_size = 0) const;
};

// Builds a compute pipeline from a SPIR-V file.
// bindings:  descriptor types for set 0, in binding order (0, 1, 2, ...)
// push_size: size in bytes of the push constant block, or 0 for none
// Returns a pipeline with VK_NULL_HANDLE members if the shader can't be loaded.
ComputePipeline create_compute_pipeline(VkDevice device, const char* spv_path,
                                        std::initializer_list<VkDescriptorType> bindings,
                                        uint32_t push_size = 0);

void destroy_compute_pipeline(VkDevice device, ComputePipeline& pipeline);

// Number of workgroups needed to cover `size` items with groups of `group_size`.
inline uint32_t group_count(uint32_t size, uint32_t group_size) { return (size + group_size - 1) / group_size; }

} // namespace vkutil
