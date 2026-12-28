#pragma once

#include "vk_helpers/vk_types.h"
#include "vk_helpers/vk_descriptors.h"
#include "vk_helpers/vk_pipelines.h"

#include <glm/vec2.hpp>
#include <glm/vec4.hpp>
#include <string>
#include <unordered_map>
#include <vector>

class ResiduaEngine;

struct SpriteId {
    uint32_t index { ~0u };
    explicit operator bool() const { return index != ~0u; }
};

class SpriteRenderer {
public:
    glm::vec2 camera { 0.f, 0.f };
    bool gap_fill { true };

    void init(ResiduaEngine& engine);
    void cleanup();

    SpriteId   load(const std::string& path);
    SpriteId   create(uint32_t width, uint32_t height, const glm::vec4* pixels);
    void       update(SpriteId sprite, const glm::vec4* pixels);
    glm::uvec2 size(SpriteId sprite) const;
    // TODO: sprites are never freed; pixel memory only grows (fine until bodies fracture a lot)

    // Queue a sprite for this frame. position is the sprite's centre, in canvas pixels.
    void draw(SpriteId sprite, glm::vec2 position, float rotation = 0.f, int layer = 0,
              bool flip_h = false, glm::vec4 tint = glm::vec4(1.f));

    // Records the queued sprites into cmd. The canvas must be in GENERAL layout.
    void record(VkCommandBuffer cmd, const AllocatedImage& canvas);

    uint32_t drawn_last_frame() const { return last_count; }

private:
    struct Sprite {
        uint32_t pixel_offset, width, height;
    };

    struct InstanceGPU {
        glm::vec2 position;
        float     rotation;
        uint32_t  pixel_offset;
        uint32_t  width;
        uint32_t  height;
        uint32_t  flip_h;
        uint32_t  _pad;
        glm::vec4 tint;
    };
    static_assert(sizeof(InstanceGPU) == 48);

    struct Queued {
        InstanceGPU instance;
        int         layer;
    };

    struct DrawPush {
        glm::vec2 camera;
        uint32_t  instance_count;
        uint32_t  instance_offset;
    };
    struct GapFillPush {
        uint32_t width, height;
    };

    struct FrameResources {
        AllocatedBuffer instances {};
        uint32_t        capacity  { 0 };
        VkDescriptorSet draw_set  { VK_NULL_HANDLE };
        VkDescriptorSet gap_set   { VK_NULL_HANDLE };
        VkImageView     canvas_view { VK_NULL_HANDLE };   
        uint32_t        pixel_capacity { 0 };            
    };

    ResiduaEngine* engine { nullptr };

    vkutil::ComputePipeline draw_pl;
    vkutil::ComputePipeline gap_fill_pl;
    DescriptorAllocatorGrowable descriptors;

    std::vector<Sprite>                       sprites;
    std::unordered_map<std::string, SpriteId> by_path;

    AllocatedBuffer pixel_buf {};
    uint32_t        pixel_capacity { 0 };
    uint32_t        pixel_count    { 0 };

    std::vector<FrameResources> frames;
    std::vector<Queued>         queue;
    std::vector<InstanceGPU>    sorted;
    uint32_t                    last_count { 0 };

    void grow_pixels(uint32_t needed);
    void grow_instances(FrameResources& frame, uint32_t needed);
    void update_sets(FrameResources& frame, const AllocatedImage& canvas);
};
