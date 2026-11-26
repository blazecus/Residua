#pragma once

#include "../physics_backend.h"
#include "../joint.h"
#include "force.h"
#include "../../renderer/vk_types.h"
#include "../../renderer/vk_descriptors.h"
#include <memory>
#include <vector>

class PhysicsEngine;

static constexpr uint32_t MAX_GPU_CONTACTS = 16384;
static constexpr uint32_t MAX_GPU_BODIES   = 4096;
static constexpr uint32_t MAX_GPU_VERTS    = 65536;
static constexpr uint32_t MAX_GPU_PAIRS    = 16384;
static constexpr uint32_t MAX_COLOR_BODIES = 4096;
static constexpr uint32_t MAX_COLOR_ADJ    = 65536;
static constexpr uint32_t COLOR_JP_ITERS   = 16;

struct GPUBodyInfo {
    glm::vec2 pos;
    float     angle;
    uint32_t  edge_offset;
    uint32_t  edge_count;
    uint32_t  sdf_offset;
    uint32_t  sdf_w;
    uint32_t  sdf_h;
    glm::vec2 com_local;
};
static_assert(sizeof(GPUBodyInfo) == 40);

struct GPUPair {
    uint32_t body_a;
    uint32_t body_b;
};
static_assert(sizeof(GPUPair) == 8);

struct GPUContact {
    glm::vec2 world_pt;
    glm::vec2 normal;
    float     depth;
    uint32_t  body_a, body_b;
    uint32_t  _pad{0};
};
static_assert(sizeof(GPUContact) == 32);

class AvbdBackend : public PhysicsBackend {
public:
    float alpha        { AVBD_ALPHA };
    float beta         { AVBD_BETA  };
    float gamma        { AVBD_GAMMA };
    int   iterations   { 10 };
    bool  postStabilize{ true };

    explicit AvbdBackend(PhysicsEngine& engine);
    void init();

    void step(PhysicsWorld& world, float dt) override;
    void reset() override;

private:
    struct JointForce {
        Force*   force      { nullptr };
        uint32_t generation { 0 };
        JointDef def;  
    };

    struct Pipeline {
        VkPipeline            pipeline   { VK_NULL_HANDLE };
        VkPipelineLayout      layout     { VK_NULL_HANDLE };
        VkDescriptorSetLayout desc_layout{ VK_NULL_HANDLE };
    };

    PhysicsEngine& engine;

    std::vector<std::unique_ptr<Force>> forces;       
    std::vector<AvbdBody>               solver_bodies; 
    std::vector<JointForce>             joint_forces;   
    std::vector<uint32_t>               colors;
    uint32_t                            max_color { 0 };

    DescriptorAllocator desc_allocator;
    Pipeline            manifold_gen_pl;
    Pipeline            coloring_pl;
    VkDescriptorSet     manifold_gen_desc { VK_NULL_HANDLE };
    VkDescriptorSet     coloring_desc     { VK_NULL_HANDLE };
    VkBuffer            bound_sdf_buf     { VK_NULL_HANDLE };
    AllocatedBuffer     body_info_buf;
    AllocatedBuffer     body_verts_buf;
    AllocatedBuffer     pair_buf;
    AllocatedBuffer     contact_buf;
    AllocatedBuffer     counter_buf;
    AllocatedBuffer     col_adj_offsets_buf;
    AllocatedBuffer     col_adj_list_buf;
    AllocatedBuffer     col_priorities_buf;
    AllocatedBuffer     col_active_buf;
    AllocatedBuffer     col_colors_buf;

    void sync_bodies(PhysicsWorld& world);
    void sync_joints(PhysicsWorld& world);
    std::unique_ptr<Force> create_force(PhysicsWorld& world, const JointDef& def);
    void apply_joint_def(PhysicsWorld& world, JointForce& jf, const JointDef& def, bool fresh);
    void remove_force(Force* f);
    void broadphase(PhysicsWorld& world);
    void run_coloring(PhysicsWorld& world);
    void run_manifold_gen(PhysicsWorld& world);
    void warm_start();
    void predict(PhysicsWorld& world, float dt);
    void iterate(PhysicsWorld& world, float dt);
    void detect_fractures(PhysicsWorld& world);
    void write_joint_reactions(PhysicsWorld& world);
};
