#pragma once

#include "physics_world.h"
#include "particle_sim.h"
#include "../renderer/vk_types.h"
#include "../renderer/vk_descriptors.h"
#include <limits>
#include <memory>
#include <optional>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <cmath>

class ResiduaEngine;
class Box2DBackend;

VkPipeline make_compute_pipeline(VkDevice device, const char* spv, VkPipelineLayout layout);

struct ContactInfo {
    uint32_t  other_id;
    glm::vec2 point;
    glm::vec2 normal;  // points from other_id toward the queried body
    float     depth;
};

struct RaycastHit {
    uint32_t  body_id;
    glm::vec2 point;
    glm::vec2 normal;
    float     distance;
};

static constexpr uint32_t COLLISION_MASK_ALL = 0xFFFFFFFFu;

static constexpr uint32_t PHYSICS_WIDTH    = 640;
static constexpr uint32_t PHYSICS_HEIGHT   = 360;
static constexpr uint32_t MAX_DRAW_LAYERS  = 4;

struct RigidBodyDrawGPU {
    glm::vec2 position;
    float     rotation;
    float     total_mass;
    glm::vec2 velocity;
    float     angular_velocity;
    float     I_com;
    uint32_t  pixel_index;
    uint32_t  body_w;
    uint32_t  body_h;
    uint32_t  sdf_offset{0};
    glm::vec2 com_local;
    uint32_t  flip_h{0u};
    uint32_t  _pad{0u};
};
static_assert(sizeof(RigidBodyDrawGPU) == 64);

class PhysicsEngine {
public:
    PhysicsWorld world;
    ParticleSim  particle_sim;

    std::unique_ptr<Box2DBackend> box2d;

    PhysicsEngine();
    ~PhysicsEngine();

    AllocatedImage  output_screen;
    AllocatedImage  velocity_image;
    AllocatedBuffer rb_draw_buf;
    AllocatedBuffer pixel_colors_buf;
    AllocatedBuffer active_indices_buf;

    struct DrawPipeline {
        VkPipeline            pipeline{VK_NULL_HANDLE};
        VkPipelineLayout      layout{VK_NULL_HANDLE};
        VkDescriptorSetLayout desc_layout{VK_NULL_HANDLE};
    } draw_pl, gap_fill_pl;

    VkDescriptorSet     draw_desc{VK_NULL_HANDLE};
    VkDescriptorSet     gap_fill_desc{VK_NULL_HANDLE};
    DescriptorAllocator desc_allocator;

    struct BodyGPUInfo {
        uint32_t pixel_index{0};
        uint32_t flipped_pixel_index{0};
        uint32_t body_w{0};
        uint32_t body_h{0};
        uint32_t sdf_offset{0};
    };
    std::vector<BodyGPUInfo> body_draw_info;
    uint32_t next_pixel{0};
    uint32_t cap_bodies{0};
    uint32_t cap_pixels{0};

    AllocatedBuffer sdf_data_buf;
    uint32_t        next_sdf_float{0};
    uint32_t        cap_sdf_floats{0};

    ResiduaEngine* engine_ref{nullptr};

    glm::vec2 camera_offset {0.f, 0.f};  // world-space top-left of the viewport

    uint32_t layer_offsets[MAX_DRAW_LAYERS]{};
    uint32_t layer_counts [MAX_DRAW_LAYERS]{};

    void init(ResiduaEngine* engine);

private:
    void grow_buffers(ResiduaEngine* engine, uint32_t needed_bodies, uint32_t needed_pixels);
    void grow_sdf_buffer(ResiduaEngine* engine, uint32_t needed_floats);

    void     apply_body_forces(float dt);
    void     upload_draw_data();
    void     run_draw(VkCommandBuffer cmd, uint32_t count, uint32_t offset);

public:
    uint32_t add_body(ResiduaEngine* engine, RigidBody body);
    uint32_t add_static_rect(ResiduaEngine* engine, glm::vec2 center, float w, float h);

    void remove_body(uint32_t idx);
    void clear();

    void mirror_body_x(uint32_t idx);

    std::optional<uint32_t> body_at(glm::vec2 world_pos) const;

    void dispatch(VkCommandBuffer cmd, float dt);

    // Physics-only step through Box2D, no draw commands.
    void step_physics(float dt);

    PhysicsStats get_stats();

    // ── Body state ─────────────────────────────────────────────────────────────
    bool      body_valid(uint32_t id) const;
    bool      is_static (uint32_t id) const;

    glm::vec2 get_position        (uint32_t id) const;
    float     get_rotation        (uint32_t id) const;
    glm::vec2 get_velocity        (uint32_t id) const;
    float     get_angular_velocity(uint32_t id) const;

    void set_position        (uint32_t id, glm::vec2 pos);
    void set_rotation        (uint32_t id, float angle);
    void set_velocity        (uint32_t id, glm::vec2 vel);
    void set_angular_velocity(uint32_t id, float omega);

    // ── Forces & impulses ──────────────────────────────────────────────────────
    void apply_force      (uint32_t id, glm::vec2 force);
    void apply_force_at   (uint32_t id, glm::vec2 force, glm::vec2 world_point);
    void apply_torque     (uint32_t id, float torque);
    void apply_impulse    (uint32_t id, glm::vec2 impulse);
    void apply_impulse_at (uint32_t id, glm::vec2 impulse, glm::vec2 world_point);

    JointId         add_joint   (const JointDef& def);
    void            remove_joint(JointId id);
    bool            joint_valid (JointId id) const;
    const JointDef& joint_def   (JointId id) const;

    void set_joint_target_angle(JointId id, float angle);
    void set_joint_target      (JointId id, glm::vec2 world_target);
    void set_joint_anchors     (JointId id, glm::vec2 anchor_a, glm::vec2 anchor_b);
    void set_joint_spring      (JointId id, float hertz, float damping_ratio,
                                float max_force = std::numeric_limits<float>::infinity());

    glm::vec2 get_joint_force (JointId id) const;
    float     get_joint_torque(JointId id) const;
    float     joint_angular_mass(JointId id) const;

    // ── Collision queries ──────────────────────────────────────────────────────
    std::vector<ContactInfo> get_contacts(uint32_t id) const;
    bool                     is_touching (uint32_t a, uint32_t b) const;

    void destroy_pixels_in_radius(glm::vec2 world_pos, float radius);
    void fracture_dirty_bodies();

    struct DirtyBodyInfo {
        // Bounding box of erased pixels in sprite pixel coords (inclusive).
        int px_min{ 1<<30}, py_min{ 1<<30};
        int px_max{-(1<<30)}, py_max{-(1<<30)};
        // Accumulated contributions of deleted pixels for incremental mass update.
        // del_pos_sum / del_r2_sum use absolute sprite pixel space: center of pixel (px,py) = (px+0.5, py+0.5).
        float     del_count{0.f};
        glm::vec2 del_pos_sum{0.f};
        float     del_r2_sum{0.f};   // sum of dot(p, p) for deleted pixel centers
    };
    std::unordered_map<uint32_t, DirtyBodyInfo> dirty_bodies_;

    // ── Raycasts ───────────────────────────────────────────────────────────────
    std::optional<RaycastHit>    raycast    (glm::vec2 origin, glm::vec2 dir, float max_dist,
                                             uint32_t mask = 0xFFFFFFFFu) const;
    std::vector<RaycastHit>      raycast_all(glm::vec2 origin, glm::vec2 dir, float max_dist,
                                             uint32_t mask = 0xFFFFFFFFu) const;
};
