#pragma once

#include "lbvh.h"
#include "rigid_body.h"
#include "joint.h"
#include "collision.h"
#include <vector>
#include <unordered_map>

struct PhysicsStats {
    float    lbvh_ms       { 0.f };
    float    broadphase_ms { 0.f };
    float    warmstart_ms  { 0.f };
    float    predict_ms    { 0.f };
    float    solver_ms     { 0.f };
    float    total_ms      { 0.f };
    uint32_t num_bodies    { 0 };
    uint32_t num_forces    { 0 };   
    uint32_t num_contacts  { 0 };

    uint32_t gpu_pairs     { 0 };
    uint32_t gpu_verts     { 0 };
    uint32_t gpu_sdf_floats{ 0 };
};

AABB compute_world_aabb(const RigidBody& rb);

struct FractureEvent {
    uint32_t  body_id;
    glm::vec2 contact_world;
    float     impulse;  
};

struct JointSlot {
    JointDef  def;
    uint32_t  generation { 0 };
    bool      active     { false };
    glm::vec2 force  {};
    float     torque { 0.f };
};

struct PhysicsWorld {
    float gravity { 200.f };

    std::vector<RigidBody>  bodies;
    std::vector<bool>       active;
    std::vector<uint32_t>   generation;  // bumped each time a slot is (re)filled by add_body
    std::vector<uint32_t>   open_slots;

    std::vector<JointSlot>  joints;
    std::vector<uint32_t>   open_joint_slots;

    LBVH lbvh;
    std::vector<AABB>     lbvh_boxes;
    std::vector<uint32_t> lbvh_index_map; // box index → body index, valid after prepare_queries()

    float        last_dt{ 1.f / 144.f };
    PhysicsStats stats;

    // Contact points per body pair, key = (a << 32) | b, normals pointing from a to b
    std::unordered_map<uint64_t, std::vector<ManifoldPoint>> contacts;

    std::vector<FractureEvent> pending_fractures;

    uint32_t   add_body(RigidBody& rb);
    uint32_t   add_static_rect(glm::vec2 center, float w, float h);
    // Also removes every joint attached to the body
    void       remove_body(uint32_t index);
    RigidBody& get_body(uint32_t index);

    JointId    add_joint(const JointDef& def);
    void       remove_joint(JointId id);
    bool       joint_valid(JointId id) const;
    JointSlot& joint(JointId id) { return joints[id.index]; }
    const JointSlot& joint(JointId id) const { return joints[id.index]; }
    void       set_joint_bodies(JointId id, uint32_t body_a, glm::vec2 anchor_a,
                                uint32_t body_b, glm::vec2 anchor_b);

    void clear();

    void prepare_queries();

private:
    void link_joint  (const JointDef& def);
    void unlink_joint(const JointDef& def);
    void build_lbvh();
};
