#include "sprite_renderer.h"
#include "residua_engine.h"

#include <stb_image.h>
#include <algorithm>
#include <cstring>
#include <tracy/Tracy.hpp>

// Makes compute shader writes visible to the next compute shader's reads and writes
static void compute_barrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier2 barrier {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers    = &barrier,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

void SpriteRenderer::init(ResiduaEngine& eng)
{
    engine = &eng;
    VkDevice device = engine->_device;

    draw_pl = vkutil::create_compute_pipeline(device, "../shaders/sprite_draw.comp.spv",
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,     // 0: instances
          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,     // 1: pixels
          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },    // 2: canvas
        sizeof(DrawPush));

    gap_fill_pl = vkutil::create_compute_pipeline(device, "../shaders/gap_fill.comp.spv",
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },    // 0: canvas
        sizeof(GapFillPush));

    std::vector<DescriptorAllocatorGrowable::PoolSizeRatio> sizes = {
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  2 },
    };
    descriptors.init(device, 2 * FRAME_OVERLAP, sizes);

    frames.resize(FRAME_OVERLAP);
    for (FrameResources& f : frames) {
        if (draw_pl.pipeline)     f.draw_set = descriptors.allocate(device, draw_pl.desc_layout);
        if (gap_fill_pl.pipeline) f.gap_set  = descriptors.allocate(device, gap_fill_pl.desc_layout);
        grow_instances(f, 256);
    }
    grow_pixels(1 << 16);
}

void SpriteRenderer::cleanup()
{
    if (!engine) return;
    VkDevice device = engine->_device;
    for (FrameResources& f : frames)
        if (f.capacity) engine->destroy_buffer(f.instances);
    frames.clear();
    if (pixel_capacity) engine->destroy_buffer(pixel_buf);
    pixel_capacity = pixel_count = 0;
    descriptors.destroy_pools(device);
    vkutil::destroy_compute_pipeline(device, draw_pl);
    vkutil::destroy_compute_pipeline(device, gap_fill_pl);
    sprites.clear();
    by_path.clear();
    engine = nullptr;
}

// ── Sprites ───────────────────────────────────────────────────────────────────

SpriteId SpriteRenderer::load(const std::string& path)
{
    if (auto it = by_path.find(path); it != by_path.end()) return it->second;

    int w, h, channels;
    stbi_uc* data = stbi_load(path.c_str(), &w, &h, &channels, STBI_rgb_alpha);
    if (!data) {
        fmt::print("SpriteRenderer: failed to load {}\n", path);
        return {};
    }

    uint32_t count = uint32_t(w * h);
    std::vector<glm::vec4> pixels(count);
    for (uint32_t i = 0; i < count; i++)
        pixels[i] = glm::vec4(data[i * 4 + 0], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]) / 255.f;
    stbi_image_free(data);

    SpriteId id = create(uint32_t(w), uint32_t(h), pixels.data());
    by_path[path] = id;
    return id;
}

SpriteId SpriteRenderer::create(uint32_t width, uint32_t height, const glm::vec4* pixels)
{
    uint32_t count = width * height;
    if (count == 0) return {};
    grow_pixels(pixel_count + count);

    auto* dst = static_cast<glm::vec4*>(pixel_buf.info.pMappedData) + pixel_count;
    std::memcpy(dst, pixels, count * sizeof(glm::vec4));

    SpriteId id { uint32_t(sprites.size()) };
    sprites.push_back({ pixel_count, width, height });
    pixel_count += count;
    return id;
}

void SpriteRenderer::update(SpriteId sprite, const glm::vec4* pixels)
{
    if (!sprite || sprite.index >= sprites.size()) return;
    const Sprite& s = sprites[sprite.index];
    // Written straight into the mapped buffer. A frame still in flight may read a mix of old and
    // new pixels for this sprite, which shows for at most one frame.
    auto* dst = static_cast<glm::vec4*>(pixel_buf.info.pMappedData) + s.pixel_offset;
    std::memcpy(dst, pixels, size_t(s.width) * s.height * sizeof(glm::vec4));
}

glm::uvec2 SpriteRenderer::size(SpriteId sprite) const
{
    if (!sprite || sprite.index >= sprites.size()) return { 0, 0 };
    return { sprites[sprite.index].width, sprites[sprite.index].height };
}

void SpriteRenderer::draw(SpriteId sprite, glm::vec2 position, float rotation, int layer, bool flip_h, glm::vec4 tint)
{
    if (!sprite || sprite.index >= sprites.size()) return;
    const Sprite& s = sprites[sprite.index];
    queue.push_back({ { position, rotation, s.pixel_offset, s.width, s.height, flip_h ? 1u : 0u, 0u, tint }, layer });
}

// ── Buffers ───────────────────────────────────────────────────────────────────

void SpriteRenderer::grow_pixels(uint32_t needed)
{
    if (needed <= pixel_capacity) return;
    uint32_t capacity = std::max(pixel_capacity, 1u << 16);
    while (capacity < needed) capacity *= 2;

    // the GPU may still be reading the old buffer
    if (pixel_capacity) vkDeviceWaitIdle(engine->_device);

    AllocatedBuffer bigger = engine->create_buffer(capacity * sizeof(glm::vec4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
    if (pixel_count)
        std::memcpy(bigger.info.pMappedData, pixel_buf.info.pMappedData, pixel_count * sizeof(glm::vec4));
    if (pixel_capacity) engine->destroy_buffer(pixel_buf);

    pixel_buf      = bigger;
    pixel_capacity = capacity;
    // descriptor sets are rewritten with the new buffer in record()
}

// Only called for the frame being recorded, whose previous submission has already finished
void SpriteRenderer::grow_instances(FrameResources& frame, uint32_t needed)
{
    if (needed <= frame.capacity) return;
    uint32_t capacity = std::max(frame.capacity, 256u);
    while (capacity < needed) capacity *= 2;

    if (frame.capacity) engine->destroy_buffer(frame.instances);
    frame.instances = engine->create_buffer(capacity * sizeof(InstanceGPU),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
    frame.capacity    = capacity;
    frame.canvas_view = VK_NULL_HANDLE;   // force a descriptor rewrite
}

void SpriteRenderer::update_sets(FrameResources& frame, const AllocatedImage& canvas)
{
    if (frame.canvas_view == canvas.imageView && frame.pixel_capacity == pixel_capacity) return;

    if (frame.draw_set) {
        DescriptorWriter w;
        w.write_buffer(0, frame.instances.buffer, frame.capacity * sizeof(InstanceGPU), 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.write_buffer(1, pixel_buf.buffer, pixel_capacity * sizeof(glm::vec4), 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.write_image (2, canvas.imageView, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        w.update_set(engine->_device, frame.draw_set);
    }
    if (frame.gap_set) {
        DescriptorWriter w;
        w.write_image(0, canvas.imageView, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        w.update_set(engine->_device, frame.gap_set);
    }
    frame.canvas_view    = canvas.imageView;
    frame.pixel_capacity = pixel_capacity;
}

// ── Recording ─────────────────────────────────────────────────────────────────

void SpriteRenderer::record(VkCommandBuffer cmd, const AllocatedImage& canvas)
{
    ZoneScoped;
    last_count = uint32_t(queue.size());
    if (queue.empty() || !draw_pl.pipeline) {
        queue.clear();
        return;
    }

    FrameResources& frame = frames[engine->_frameNumber % FRAME_OVERLAP];
    grow_instances(frame, uint32_t(queue.size()));
    update_sets(frame, canvas);

    // lowest layer first; stable so equal layers keep submission order
    std::stable_sort(queue.begin(), queue.end(), [](const Queued& a, const Queued& b) { return a.layer < b.layer; });
    auto* dst = static_cast<InstanceGPU*>(frame.instances.info.pMappedData);
    for (size_t i = 0; i < queue.size(); i++) dst[i] = queue[i].instance;

    // one dispatch per layer, with a barrier between, so higher layers land on top
    for (size_t begin = 0; begin < queue.size();) {
        size_t end = begin;
        while (end < queue.size() && queue[end].layer == queue[begin].layer) end++;

        DrawPush push { camera, uint32_t(end - begin), uint32_t(begin) };
        draw_pl.dispatch(cmd, frame.draw_set, push.instance_count, 1, 1, &push, sizeof(push));
        compute_barrier(cmd);
        begin = end;
    }

    if (gap_fill && gap_fill_pl.pipeline) {
        GapFillPush push { canvas.imageExtent.width, canvas.imageExtent.height };
        gap_fill_pl.dispatch(cmd, frame.gap_set,
            vkutil::group_count(push.width, 8), vkutil::group_count(push.height, 8), 1, &push, sizeof(push));
        compute_barrier(cmd);
    }

    queue.clear();
}
