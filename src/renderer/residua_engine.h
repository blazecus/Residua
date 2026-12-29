#pragma once

#include <deque>
#include <functional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#define SDL_MAIN_HANDLED 
#include <SDL.h>
#include <SDL_vulkan.h>

#include "vk_helpers/vk_types.h"
#include "vk_helpers/vk_images.h"
#include "vk_helpers/vk_initializers.h"
#include "vk_helpers/vk_descriptors.h"
#include "vk_helpers/vk_pipelines.h"
#include "sprite_renderer.h"
#include "body_renderer.h"

#include <vk_mem_alloc.h>
#include <glm/vec4.hpp>
#include <chrono>

struct DeletionQueue {
    std::deque<std::function<void()>> deletors;

    void push_function(std::function<void()>&& function)
    {
        deletors.push_back(function);
    }

    void flush()
    {
        for (auto it = deletors.rbegin(); it != deletors.rend(); it++) {
            (*it)();
        }
        deletors.clear();
    }
};

struct FrameData {
    VkSemaphore _swapchainSemaphore;
    VkFence     _renderFence;

    DescriptorAllocatorGrowable _frameDescriptors;
    DeletionQueue               _deletionQueue;

    VkCommandPool   _commandPool;
    VkCommandBuffer _mainCommandBuffer;
};

constexpr unsigned int FRAME_OVERLAP = 2;

struct EngineStats {
    float frametime;
};

// pixel grid size
static constexpr uint32_t CANVAS_WIDTH  = 480;
static constexpr uint32_t CANVAS_HEIGHT = 270;

struct CanvasViewport {
    VkRect2D rect  { { 0, 0 }, { CANVAS_WIDTH, CANVAS_HEIGHT } }; 
    float    scale { 1.f };                                      
};

class ResiduaEngine {
public:
    bool _isInitialized { false };
    int  _frameNumber   { 0 };

    VkExtent2D         _windowExtent { 1700, 900 };
    struct SDL_Window* _window       { nullptr };

    VkInstance               _instance;
    VkDebugUtilsMessengerEXT _debug_messenger;
    VkPhysicalDevice         _chosenGPU;
    VkDevice                 _device;

    VkQueue  _graphicsQueue;
    uint32_t _graphicsQueueFamily;

    FrameData _frames[FRAME_OVERLAP];

    VkSurfaceKHR   _surface;
    VkSwapchainKHR _swapchain;
    VkFormat       _swapchainImageFormat;
    VkExtent2D     _swapchainExtent;
    VkExtent2D     _drawExtent;

    std::vector<VkImage>     _swapchainImages;
    std::vector<VkImageView> _swapchainImageViews;
    std::vector<VkSemaphore> _renderSemaphores;

    DeletionQueue _mainDeletionQueue;

    VmaAllocator _allocator;

    AllocatedImage _drawImage;
    CanvasViewport _canvasViewport;
    glm::vec4 clear_color { 0.08f, 0.09f, 0.12f, 0.f };

    DescriptorAllocatorGrowable _globalDescriptorAllocator;

    SpriteRenderer sprites;
    BodyRenderer   bodies;
    const Physics* physics { nullptr };   // bodies to draw each frame

    // vk submit structures
    VkFence         _immFence;
    VkCommandBuffer _immCommandBuffer;
    VkCommandPool   _immCommandPool;

    EngineStats stats;

    // get engine singleton
    static ResiduaEngine& Get();

    void init(VkExtent2D windowExtent, struct SDL_Window* window);

    void cleanup();

    void draw();
    void draw_main(VkCommandBuffer cmd);
    void draw_imgui(VkCommandBuffer cmd, VkImageView targetImageView);

    FrameData& get_current_frame();

    static CanvasViewport canvas_viewport(VkExtent2D screen);
    glm::vec2 window_to_canvas(glm::vec2 window_pos) const;

    AllocatedBuffer create_buffer(size_t allocSize, VkBufferUsageFlags usage, VmaMemoryUsage memoryUsage);

    AllocatedImage create_image(VkExtent3D size, VkFormat format, VkImageUsageFlags usage, bool mipmapped = false);
    AllocatedImage create_image(void* data, VkExtent3D size, VkFormat format, VkImageUsageFlags usage, bool mipmapped = false);

    void immediate_submit(std::function<void(VkCommandBuffer cmd)>&& function);

    void destroy_image(const AllocatedImage& img);
    void destroy_buffer(const AllocatedBuffer& buffer);

    bool resize_requested { false };

    float _dt { 0.007f };
    std::function<void()> ui_callback;
    std::function<void(VkCommandBuffer)> compute_callback;
    bool freeze_rendering { false };

    void process_renderer_input(SDL_Event& e);

    void draw_frame();

private:
    void init_vulkan();
    void init_swapchain();
    void create_swapchain(uint32_t width, uint32_t height);
    void resize_swapchain();
    void destroy_swapchain();
    void init_commands();
    void init_descriptors();
    void init_sprites();
    void init_sync_structures();
    void init_imgui();
};
