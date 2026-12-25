#pragma once

#include "rigid_body.h"
#include "joint.h"
#include <vector>
#include <unordered_map>

struct ManifoldPoint {
    glm::vec2 position;
    glm::vec2 normal;
    float     depth;
};

struct PhysicsStats {
    float    step_ms      { 0.f };
    uint32_t num_bodies   { 0 };
    uint32_t num_joints   { 0 };
    uint32_t num_contacts { 0 };
};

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
    float gravity { 300.f };

    std::vector<RigidBody>  bodies;
    std::vector<bool>       active;
    std::vector<uint32_t>   generation;  
    std::vector<uint32_t>   open_slots;

    std::vector<JointSlot>  joints;
    std::vector<uint32_t>   open_joint_slots;

    float        last_dt{ 1.f / 144.f };
    PhysicsStats stats;

    std::unordered_map<uint64_t, std::vector<ManifoldPoint>> contacts;

    std::vector<FractureEvent> pending_fractures;

    uint32_t   add_body(RigidBody& rb);
    uint32_t   add_static_rect(glm::vec2 center, float w, float h);
    // Also removes every joint attached to the body
    void       remove_body(uint32_t index);

    JointId    add_joint(const JointDef& def);
    void       remove_joint(JointId id);
    bool       joint_valid(JointId id) const;
    JointSlot& joint(JointId id) { return joints[id.index]; }
    const JointSlot& joint(JointId id) const { return joints[id.index]; }
    void       set_joint_bodies(JointId id, uint32_t body_a, glm::vec2 anchor_a,
                                uint32_t body_b, glm::vec2 anchor_b);

    void clear();

private:
    void link_joint  (const JointDef& def);
    void unlink_joint(const JointDef& def);
};
