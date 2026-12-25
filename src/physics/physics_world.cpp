#include "physics_world.h"
#include "shape_gen.h"
#include <algorithm>
#include <cmath>

uint32_t PhysicsWorld::add_body(RigidBody& rb) {
    if (!open_slots.empty()) {
        uint32_t slot = open_slots.back();
        open_slots.pop_back();
        bodies[slot] = rb;
        active[slot] = true;
        generation[slot]++;
        return slot;
    }
    bodies.push_back(rb);
    active.push_back(true);
    generation.push_back(1);
    return (uint32_t)bodies.size() - 1;
}

void PhysicsWorld::remove_body(uint32_t index) {
    for (uint32_t j = 0; j < (uint32_t)joints.size(); j++) {
        const JointSlot& slot = joints[j];
        if (!slot.active) continue;
        bool uses_b = !slot.def.world_anchored() && slot.def.body_b == index;
        if (slot.def.body_a == index || uses_b)
            remove_joint({ j, slot.generation });
    }

    active[index] = false;
    open_slots.push_back(index);
    bodies[index].joint_connected.clear();
}

uint32_t PhysicsWorld::add_static_rect(glm::vec2 center, float w, float h) {
    RigidBody rb;
    rb.position    = glm::vec3(center, 0.f);
    rb.inv_mass    = 0.f;
    rb.inv_inertia = 0.f;
    rb.mass        = 0.f;
    rb.inertia     = 0.f;

    float hw = w * 0.5f, hh = h * 0.5f;
    rb.shape = {
        { -hw, -hh },
        {  hw, -hh },
        {  hw,  hh },
        { -hw,  hh },
    };

    uint32_t iw = (uint32_t)std::max(1.f, std::round(w));
    uint32_t ih = (uint32_t)std::max(1.f, std::round(h));
    LoadedBodyImage img;
    img.width  = iw;
    img.height = ih;
    img.pixels.assign(iw * ih, glm::vec4(1.f));

    rb.sprite = img;

    return add_body(rb);
}

// Jointed bodies don't collide with each other
void PhysicsWorld::link_joint(const JointDef& def) {
    if (def.world_anchored()) return;
    uint32_t a = def.body_a, b = def.body_b;
    if (a < bodies.size() && b < bodies.size()) {
        bodies[a].joint_connected.push_back(b);
        bodies[b].joint_connected.push_back(a);
    }
}

// Removes one link per joint, so a pair joined twice stays filtered until both joints are gone
void PhysicsWorld::unlink_joint(const JointDef& def) {
    if (def.world_anchored()) return;
    auto unlink = [this](uint32_t from, uint32_t to) {
        if (from >= bodies.size()) return;
        auto& jc = bodies[from].joint_connected;
        auto  it = std::find(jc.begin(), jc.end(), to);
        if (it != jc.end()) jc.erase(it);
    };
    unlink(def.body_a, def.body_b);
    unlink(def.body_b, def.body_a);
}

JointId PhysicsWorld::add_joint(const JointDef& def) {
    uint32_t index;
    if (!open_joint_slots.empty()) {
        index = open_joint_slots.back();
        open_joint_slots.pop_back();
    } else {
        index = (uint32_t)joints.size();
        joints.emplace_back();
    }
    JointSlot& slot = joints[index];
    slot.def    = def;
    slot.active = true;
    slot.generation++;
    slot.force  = {};
    slot.torque = 0.f;
    link_joint(def);
    return { index, slot.generation };
}

void PhysicsWorld::remove_joint(JointId id) {
    if (!joint_valid(id)) return;
    JointSlot& slot = joints[id.index];
    unlink_joint(slot.def);
    slot.active = false;
    open_joint_slots.push_back(id.index);
}

bool PhysicsWorld::joint_valid(JointId id) const {
    return id.index < joints.size() && joints[id.index].active && joints[id.index].generation == id.generation;
}

void PhysicsWorld::set_joint_bodies(JointId id, uint32_t body_a, glm::vec2 anchor_a,
                                    uint32_t body_b, glm::vec2 anchor_b) {
    if (!joint_valid(id)) return;
    JointDef& def = joints[id.index].def;
    unlink_joint(def);
    def.body_a   = body_a;
    def.anchor_a = anchor_a;
    def.body_b   = body_b;
    def.anchor_b = anchor_b;
    link_joint(def);
}

void PhysicsWorld::clear() {
    bodies.clear();
    active.clear();
    generation.clear();
    open_slots.clear();
    // Keep joint slots (and their generations) so ids from before the clear stay invalid
    open_joint_slots.clear();
    for (uint32_t j = 0; j < (uint32_t)joints.size(); j++) {
        joints[j].active = false;
        open_joint_slots.push_back(j);
    }
    contacts.clear();
    pending_fractures.clear();
}
