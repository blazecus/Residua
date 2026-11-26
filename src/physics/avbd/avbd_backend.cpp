#include "avbd_backend.h"
#include "joints.h"
#include "spring.h"
#include "manifold.h"
#include "../physics_engine.h"
#include "../shape_gen.h"
#include "../../renderer/residua_engine.h"
#include <glm/gtx/rotate_vector.hpp>
#include <algorithm>
#include <chrono>
#include <tracy/Tracy.hpp>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <execution>
#include <mutex>
#include <numeric>
#include <unordered_set>

namespace {

constexpr float TWO_PI = 6.28318530718f;

float elapsed_ms(std::chrono::system_clock::time_point a, std::chrono::system_clock::time_point b)
{
    return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count() / 1000.f;
}

float mass_from_inverse_sum(float inv_sum) { return inv_sum > 1e-8f && std::isfinite(inv_sum) ? 1.f / inv_sum : 0.f; }

struct SpringCoeffs { float stiffness; float damping; };
SpringCoeffs spring_coeffs(float hertz, float ratio, float eff_mass)
{
    if (!(hertz > 0.f) || !(eff_mass > 0.f)) return { 0.f, 0.f };
    float omega = TWO_PI * hertz;
    return { eff_mass * omega * omega, 2.f * eff_mass * ratio * omega };
}

bool same_structure(const JointDef& a, const JointDef& b)
{
    return a.type == b.type && a.body_a == b.body_a && a.body_b == b.body_b;
}

} 

AvbdBackend::AvbdBackend(PhysicsEngine& engine) : engine(engine) {}

void AvbdBackend::init()
{
    ResiduaEngine* re     = engine.engine_ref;
    VkDevice       device = re->_device;

    DescriptorAllocator::PoolSizeRatio pool_ratios[] = {
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12.f },
    };
    desc_allocator.init_pool(device, 4, pool_ratios);

    // ── Manifold-gen ─────────────────────────────────────────────────
    {
        auto& pl = manifold_gen_pl;
        DescriptorLayoutBuilder b;
        b.add_binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // body_info_buf
        b.add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // engine sdf_data_buf
        b.add_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // body_verts_buf
        b.add_binding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // pair_buf
        b.add_binding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // contact_buf
        b.add_binding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // counter_buf
        pl.desc_layout = b.build(device, VK_SHADER_STAGE_COMPUTE_BIT);

        struct MgenPC { uint32_t pair_count; uint32_t max_contacts; float sdf_scale; };
        VkPushConstantRange pc { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MgenPC) };
        VkPipelineLayoutCreateInfo li {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount         = 1,
            .pSetLayouts            = &pl.desc_layout,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges    = &pc,
        };
        VK_CHECK(vkCreatePipelineLayout(device, &li, nullptr, &pl.layout));
        pl.pipeline = make_compute_pipeline(device, "../shaders/manifold_gen.comp.spv", pl.layout);

        manifold_gen_desc = desc_allocator.allocate(device, pl.desc_layout);

        body_info_buf = re->create_buffer(
            MAX_GPU_BODIES   * sizeof(GPUBodyInfo),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
        body_verts_buf = re->create_buffer(
            MAX_GPU_VERTS    * sizeof(glm::vec2),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
        pair_buf = re->create_buffer(
            MAX_GPU_PAIRS    * sizeof(GPUPair),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
        contact_buf = re->create_buffer(
            MAX_GPU_CONTACTS * sizeof(GPUContact),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_GPU_TO_CPU);
        counter_buf = re->create_buffer(
            sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_GPU_TO_CPU);

        DescriptorWriter w;
        w.write_buffer(0, body_info_buf.buffer,  MAX_GPU_BODIES   * sizeof(GPUBodyInfo), 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.write_buffer(2, body_verts_buf.buffer, MAX_GPU_VERTS    * sizeof(glm::vec2),   0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.write_buffer(3, pair_buf.buffer,       MAX_GPU_PAIRS    * sizeof(GPUPair),     0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.write_buffer(4, contact_buf.buffer,    MAX_GPU_CONTACTS * sizeof(GPUContact),  0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.write_buffer(5, counter_buf.buffer,    sizeof(uint32_t),                       0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.update_set(device, manifold_gen_desc);
    }

    // ── Body-coloring ─────────────────────────────
    {
        auto& pl = coloring_pl;
        DescriptorLayoutBuilder b;
        b.add_binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // adj_offsets
        b.add_binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // adj_list
        b.add_binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // priorities
        b.add_binding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // active_flags
        b.add_binding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); // colors
        pl.desc_layout = b.build(device, VK_SHADER_STAGE_COMPUTE_BIT);

        VkPushConstantRange pc { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t) };
        VkPipelineLayoutCreateInfo li {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount         = 1,
            .pSetLayouts            = &pl.desc_layout,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges    = &pc,
        };
        VK_CHECK(vkCreatePipelineLayout(device, &li, nullptr, &pl.layout));
        pl.pipeline = make_compute_pipeline(device, "../shaders/body_coloring.comp.spv", pl.layout);

        col_adj_offsets_buf = re->create_buffer(
            (MAX_COLOR_BODIES + 1) * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
        col_adj_list_buf = re->create_buffer(
            MAX_COLOR_ADJ * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
        col_priorities_buf = re->create_buffer(
            MAX_COLOR_BODIES * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
        col_active_buf = re->create_buffer(
            MAX_COLOR_BODIES * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU);
        col_colors_buf = re->create_buffer(
            MAX_COLOR_BODIES * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_CPU_ONLY);

        coloring_desc = desc_allocator.allocate(device, pl.desc_layout);
        DescriptorWriter w;
        w.write_buffer(0, col_adj_offsets_buf.buffer, (MAX_COLOR_BODIES+1)*sizeof(uint32_t), 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.write_buffer(1, col_adj_list_buf.buffer,    MAX_COLOR_ADJ*sizeof(uint32_t),        0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.write_buffer(2, col_priorities_buf.buffer,  MAX_COLOR_BODIES*sizeof(uint32_t),     0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.write_buffer(3, col_active_buf.buffer,      MAX_COLOR_BODIES*sizeof(uint32_t),     0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.write_buffer(4, col_colors_buf.buffer,      MAX_COLOR_BODIES*sizeof(uint32_t),     0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.update_set(device, coloring_desc);
    }

    re->_mainDeletionQueue.push_function([this, device]() {
        vkDestroyPipeline(device, manifold_gen_pl.pipeline, nullptr);
        vkDestroyPipeline(device, coloring_pl.pipeline,     nullptr);
        vkDestroyPipelineLayout(device, manifold_gen_pl.layout, nullptr);
        vkDestroyPipelineLayout(device, coloring_pl.layout,     nullptr);
        vkDestroyDescriptorSetLayout(device, manifold_gen_pl.desc_layout, nullptr);
        vkDestroyDescriptorSetLayout(device, coloring_pl.desc_layout,     nullptr);
        desc_allocator.destroy_pool(device);
    });
}

void AvbdBackend::reset()
{
    forces.clear();
    solver_bodies.clear();
    joint_forces.clear();
    colors.clear();
    max_color = 0;
}

void AvbdBackend::step(PhysicsWorld& world, float dt)
{
    ZoneScoped;
    world.contacts.clear();

    auto t0 = std::chrono::system_clock::now();
    sync_bodies(world);
    sync_joints(world);
    broadphase(world);
    auto t1 = std::chrono::system_clock::now();
    run_coloring(world);
    run_manifold_gen(world);
    auto t2 = std::chrono::system_clock::now();
    warm_start();
    auto t3 = std::chrono::system_clock::now();
    predict(world, dt);
    auto t4 = std::chrono::system_clock::now();
    iterate(world, dt);
    auto t5 = std::chrono::system_clock::now();
    detect_fractures(world);
    write_joint_reactions(world);

    world.stats.broadphase_ms = elapsed_ms(t0, t1);
    world.stats.warmstart_ms  = elapsed_ms(t2, t3);
    world.stats.predict_ms    = elapsed_ms(t3, t4);
    world.stats.solver_ms     = elapsed_ms(t4, t5);
    world.stats.num_forces    = (uint32_t)forces.size();
}

void AvbdBackend::sync_bodies(PhysicsWorld& world)
{
    solver_bodies.resize(world.bodies.size());
    for (uint32_t i = 0; i < (uint32_t)world.bodies.size(); i++) {
        AvbdBody& sb = solver_bodies[i];
        if (sb.generation == world.generation[i]) continue;
        // New occupant of this slot: start from rest so it doesn't inherit stale acceleration
        sb = {};
        sb.generation    = world.generation[i];
        sb.prev_velocity = world.bodies[i].velocity;
    }
}

void AvbdBackend::remove_force(Force* f)
{
    auto it = std::find_if(forces.begin(), forces.end(),
        [f](const std::unique_ptr<Force>& p) { return p.get() == f; });
    if (it != forces.end()) forces.erase(it);
}

void AvbdBackend::sync_joints(PhysicsWorld& world)
{
    auto body_ok = [&](uint32_t i) { return i < world.bodies.size() && world.active[i]; };

    joint_forces.resize(world.joints.size());
    for (uint32_t j = 0; j < (uint32_t)world.joints.size(); j++) {
        const JointSlot& slot = world.joints[j];
        JointForce&      jf   = joint_forces[j];
        bool live = slot.active && body_ok(slot.def.body_a) &&
                    (slot.def.world_anchored() || body_ok(slot.def.body_b));

        if (jf.force && !(live && jf.generation == slot.generation && same_structure(jf.def, slot.def))) {
            remove_force(jf.force);
            jf = {};
        }
        if (!live) continue;

        bool fresh = jf.force == nullptr;
        if (fresh) {
            auto f = create_force(world, slot.def);
            jf.force      = f.get();
            jf.generation = slot.generation;
            forces.push_back(std::move(f));
        }
        apply_joint_def(world, jf, slot.def, fresh);
        jf.def = slot.def;
    }
}

std::unique_ptr<Force> AvbdBackend::create_force(PhysicsWorld& world, const JointDef& def)
{
    constexpr float INF = std::numeric_limits<float>::infinity();
    switch (def.type) {
    case JointType::Revolute:
        return std::make_unique<DistanceJoint>(&world, def.body_a, def.body_b, def.anchor_a, def.anchor_b);
    case JointType::Weld: {
        // A DistanceJoint with an infinitely stiff angle row
        auto j = std::make_unique<DistanceJoint>(&world, def.body_a, def.body_b,
                                                 def.anchor_a, def.anchor_b, INF, 1.f);
        j->stiffness[2] = INF;
        j->penalty[2]   = AVBD_PENALTY_MAX * 0.01f;
        return j;
    }
    case JointType::AngleSpring:
        return std::make_unique<AngleAnchor>(&world, def.body_a);
    case JointType::Target:
        return std::make_unique<MouseDrag>(&world, def.body_a, def.anchor_a, def.target, 0.f);
    case JointType::Distance:
        return std::make_unique<Spring>(&world, def.body_a, def.body_b, def.anchor_a, def.anchor_b,
                                        def.rest_length, INF);
    }
    return nullptr;
}

// Spring parameters only reset the penalty when they actually change, so the solver can keep
// adapting it between edits
void AvbdBackend::apply_joint_def(PhysicsWorld& world, JointForce& jf, const JointDef& def, bool fresh)
{
    const JointDef& old  = jf.def;
    const RigidBody& ba  = world.bodies[def.body_a];
    bool anchors_moved   = !fresh && (def.anchor_a != old.anchor_a || def.anchor_b != old.anchor_b);

    switch (def.type) {
    case JointType::Revolute: {
        auto* j = static_cast<DistanceJoint*>(jf.force);
        const RigidBody& bb = world.bodies[def.body_b];
        j->rA_local         = def.anchor_a;
        j->rB_local         = def.anchor_b;
        j->rest_angle       = def.target_angle;
        j->angular_reaction = def.angular_reaction;
        // Stale warm-start impulses would kick a joint whose anchors jumped (e.g. turning around)
        if (anchors_moved) std::fill(std::begin(j->lambda), std::end(j->lambda), 0.f);

        float inv_i = (def.angular_reaction ? ba.inv_inertia : 0.f) + bb.inv_inertia;
        SpringCoeffs s = spring_coeffs(def.hertz, def.damping_ratio, mass_from_inverse_sum(inv_i));
        if (s.stiffness <= 0.f) {
            j->bend_stiffness = 0.f;
        } else if (fresh || s.stiffness != j->stiffness[2] || s.damping != j->bend_damping ||
                   def.max_force != j->max_torque || j->bend_stiffness <= 0.f) {
            j->bend_stiffness = s.stiffness;
            j->bend_damping   = s.damping;
            j->max_torque     = def.max_force;
            j->stiffness[2]   = s.stiffness;
            j->penalty[2]     = s.stiffness;
            j->fmax[2]        =  def.max_force;
            j->fmin[2]        = -def.max_force;
        }
        break;
    }
    case JointType::Weld: {
        auto* j = static_cast<DistanceJoint*>(jf.force);
        j->rA_local   = def.anchor_a;
        j->rB_local   = def.anchor_b;
        j->rest_angle = def.target_angle;
        if (anchors_moved || def.target_angle != old.target_angle)
            std::fill(std::begin(j->lambda), std::end(j->lambda), 0.f);
        break;
    }
    case JointType::AngleSpring: {
        auto* j = static_cast<AngleAnchor*>(jf.force);
        j->rest_angle = def.target_angle;
        SpringCoeffs s = spring_coeffs(def.hertz, def.damping_ratio, mass_from_inverse_sum(ba.inv_inertia));
        if (fresh || s.stiffness != j->stiffness[0] || s.damping != j->bend_damping || def.max_force != j->max_torque) {
            j->bend_stiffness = s.stiffness;
            j->bend_damping   = s.damping;
            j->max_torque     = def.max_force;
            j->stiffness[0]   = s.stiffness;
            j->penalty[0]     = s.stiffness;
            j->fmax[0]        =  def.max_force;
            j->fmin[0]        = -def.max_force;
        }
        break;
    }
    case JointType::Target: {
        auto* j = static_cast<MouseDrag*>(jf.force);
        j->r_local = def.anchor_a;
        j->target  = def.target;
        SpringCoeffs s = spring_coeffs(def.hertz, def.damping_ratio, ba.mass);
        if (fresh || s.stiffness != j->stiffness[0]) {
            j->stiffness[0] = j->stiffness[1] = s.stiffness;
            j->penalty[0]   = j->penalty[1]   = s.stiffness;
            j->fmax[0] = j->fmax[1] =  def.max_force;
            j->fmin[0] = j->fmin[1] = -def.max_force;
        }
        break;
    }
    case JointType::Distance: {
        auto* j = static_cast<Spring*>(jf.force);
        const RigidBody& bb = world.bodies[def.body_b];
        j->rA_local    = def.anchor_a;
        j->rB_local    = def.anchor_b;
        j->rest_length = def.rest_length;
        SpringCoeffs s = spring_coeffs(def.hertz, def.damping_ratio,
                                       mass_from_inverse_sum(ba.inv_mass + bb.inv_mass));
        // 0 Hz is a rigid rod
        float k = s.stiffness > 0.f ? s.stiffness : std::numeric_limits<float>::infinity();
        if (fresh || k != j->stiffness[0]) {
            j->stiffness[0] = k;
            j->penalty[0]   = std::isinf(k) ? AVBD_PENALTY_MAX * 0.01f : k;
        }
        break;
    }
    }
}

void AvbdBackend::write_joint_reactions(PhysicsWorld& world)
{
    for (uint32_t j = 0; j < (uint32_t)joint_forces.size() && j < (uint32_t)world.joints.size(); j++) {
        const JointForce& jf   = joint_forces[j];
        JointSlot&        slot = world.joints[j];
        if (!jf.force || !slot.active) continue;
        const Force& f = *jf.force;

        switch (slot.def.type) {
        case JointType::Revolute:
        case JointType::Weld:
            slot.force  = { f.lambda[0], f.lambda[1] };
            slot.torque = f.rows() > 2 ? f.lambda[2] : 0.f;
            break;
        case JointType::AngleSpring:
            slot.force  = {};
            slot.torque = -f.lambda[0];
            break;
        case JointType::Target:
            slot.force  = { -f.lambda[0], -f.lambda[1] };
            slot.torque = 0.f;
            break;
        case JointType::Distance: {
            const auto&      sp = static_cast<const Spring&>(f);
            const RigidBody& ba = world.bodies[sp.bodyA];
            const RigidBody& bb = world.bodies[sp.bodyB];
            glm::vec2 d = glm::vec2(ba.position) + glm::rotate(sp.rA_local, ba.position.z)
                        - glm::vec2(bb.position) - glm::rotate(sp.rB_local, bb.position.z);
            float len   = glm::length(d);
            slot.force  = len > 1e-6f ? d / len * f.lambda[0] : glm::vec2(0.f);
            slot.torque = 0.f;
            break;
        }
        }
    }
}

void AvbdBackend::broadphase(PhysicsWorld& world)
{
    const auto& bodies    = world.bodies;
    const auto& active    = world.active;
    const auto& boxes     = world.lbvh_boxes;
    const auto& index_map = world.lbvh_index_map;

    auto jointed = [&](uint32_t i, uint32_t j) {
        for (uint32_t c : bodies[i].joint_connected) if (c == j) return true;
        return false;
    };

    // Drop contacts that separated, lost a body, or whose bodies were since jointed together
    forces.erase(std::remove_if(forces.begin(), forces.end(),
        [&](const std::unique_ptr<Force>& f) -> bool {
            if (!f->is_contact()) return false;
            uint32_t i = f->bodyA, j = f->bodyB;
            if (i >= bodies.size() || !active[i]) return true;
            if (j >= bodies.size() || !active[j]) return true;
            if (jointed(i, j)) return true;
            return !AABB_intersects(compute_world_aabb(bodies[i]),
                                    compute_world_aabb(bodies[j]));
        }),
        forces.end());

    std::unordered_set<uint64_t> existing;
    existing.reserve(forces.size() * 2);
    for (const auto& f : forces) {
        if (!f->is_contact()) continue;
        uint32_t a = std::min(f->bodyA, f->bodyB);
        uint32_t b = std::max(f->bodyA, f->bodyB);
        existing.insert(((uint64_t)a << 32) | b);
    }

    std::vector<std::pair<uint32_t,uint32_t>> new_pairs;
    std::mutex new_pairs_mtx;

    std::vector<uint32_t> li_range((uint32_t)index_map.size());
    std::iota(li_range.begin(), li_range.end(), 0u);

    std::for_each(std::execution::par, li_range.begin(), li_range.end(),
        [&](uint32_t li) {
            std::vector<int> local_cands;
            lbvh_query_AABB(world.lbvh, boxes[li], local_cands);

            std::vector<std::pair<uint32_t,uint32_t>> local_new;
            for (int lj : local_cands) {
                if (lj <= (int)li) continue;
                uint32_t i = index_map[li];
                uint32_t j = index_map[lj];
                const RigidBody& bi = bodies[i];
                const RigidBody& bj = bodies[j];
                if (!(bi.collision_layer & bj.collision_mask)) continue;
                if (!(bj.collision_layer & bi.collision_mask)) continue;
                if (jointed(i, j)) continue;
                uint32_t a = std::min(i, j), b = std::max(i, j);
                if (!existing.count(((uint64_t)a << 32) | b))
                    local_new.push_back({i, j});
            }

            if (!local_new.empty()) {
                std::lock_guard lock(new_pairs_mtx);
                for (auto p : local_new) new_pairs.push_back(p);
            }
        });

    for (auto [i, j] : new_pairs)
        forces.push_back(std::make_unique<Manifold>(&world, &solver_bodies, i, j));
}

void AvbdBackend::run_coloring(PhysicsWorld& world)
{
    const uint32_t body_count = (uint32_t)world.bodies.size();
    if (body_count > MAX_COLOR_BODIES || coloring_pl.pipeline == VK_NULL_HANDLE) {
        printf("too many bodies");
        colors.clear();
        return;
    }

    std::vector<std::vector<uint32_t>> adj(body_count);
    for (const auto& f : forces) {
        if (!f) continue;
        uint32_t a = f->bodyA, b = f->bodyB;
        if (a >= body_count || b >= body_count) continue;
        if (world.bodies[a].inv_mass == 0.f || world.bodies[b].inv_mass == 0.f) continue;
        adj[a].push_back(b);
        adj[b].push_back(a);
    }

    auto* off_ptr = static_cast<uint32_t*>(col_adj_offsets_buf.info.pMappedData);
    auto* lst_ptr = static_cast<uint32_t*>(col_adj_list_buf.info.pMappedData);
    auto* pri_ptr = static_cast<uint32_t*>(col_priorities_buf.info.pMappedData);
    auto* act_ptr = static_cast<uint32_t*>(col_active_buf.info.pMappedData);

    uint32_t adj_total = 0;
    for (uint32_t i = 0; i < body_count; i++) {
        off_ptr[i] = adj_total;
        if (adj_total + (uint32_t)adj[i].size() <= MAX_COLOR_ADJ) {
            for (uint32_t nb : adj[i]) lst_ptr[adj_total++] = nb;
        } else {
            adj_total = MAX_COLOR_ADJ;
        }
    }
    off_ptr[body_count] = adj_total;

    for (uint32_t i = 0; i < body_count; i++) {
        pri_ptr[i] = (uint32_t)rand();
        act_ptr[i] = (world.active[i] && world.bodies[i].inv_mass > 0.f) ? 1u : 0u;
    }

    engine.engine_ref->immediate_submit([&](VkCommandBuffer icmd) {
        vkCmdFillBuffer(icmd, col_colors_buf.buffer, 0,
                        body_count * sizeof(uint32_t), 0u);

        VkBufferMemoryBarrier2 pre_barriers[5] = {
            {
                .sType         = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                .buffer = col_colors_buf.buffer, .offset = 0, .size = VK_WHOLE_SIZE,
            },
            {
                .sType         = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
                .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
                .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                .buffer = col_adj_offsets_buf.buffer, .offset = 0, .size = VK_WHOLE_SIZE,
            },
            {
                .sType         = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
                .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
                .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                .buffer = col_adj_list_buf.buffer, .offset = 0, .size = VK_WHOLE_SIZE,
            },
            {
                .sType         = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
                .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
                .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                .buffer = col_priorities_buf.buffer, .offset = 0, .size = VK_WHOLE_SIZE,
            },
            {
                .sType         = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                .srcStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
                .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
                .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                .buffer = col_active_buf.buffer, .offset = 0, .size = VK_WHOLE_SIZE,
            },
        };
        VkDependencyInfo pre_dep {
            .sType                    = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount  = 5,
            .pBufferMemoryBarriers     = pre_barriers,
        };
        vkCmdPipelineBarrier2(icmd, &pre_dep);

        vkCmdBindPipeline(icmd, VK_PIPELINE_BIND_POINT_COMPUTE, coloring_pl.pipeline);
        vkCmdBindDescriptorSets(icmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            coloring_pl.layout, 0, 1, &coloring_desc, 0, nullptr);
        vkCmdPushConstants(icmd, coloring_pl.layout,
            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &body_count);

        const uint32_t groups = (body_count + 63) / 64;
        for (uint32_t iter = 0; iter < COLOR_JP_ITERS; iter++) {
            vkCmdDispatch(icmd, groups, 1, 1);
            if (iter + 1 < COLOR_JP_ITERS) {
                VkBufferMemoryBarrier2 iter_barrier {
                    .sType         = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                    .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
                    .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                    .buffer = col_colors_buf.buffer, .offset = 0, .size = VK_WHOLE_SIZE,
                };
                VkDependencyInfo iter_dep {
                    .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .bufferMemoryBarrierCount = 1,
                    .pBufferMemoryBarriers    = &iter_barrier,
                };
                vkCmdPipelineBarrier2(icmd, &iter_dep);
            }
        }
    });

    auto* col_ptr = static_cast<const uint32_t*>(col_colors_buf.info.pMappedData);
    colors.assign(col_ptr, col_ptr + body_count);
    max_color = 0;
    for (uint32_t i = 0; i < body_count; i++)
        if (colors[i] != 0xFFFFFFFFu && colors[i] > max_color)
            max_color = colors[i];
}

void AvbdBackend::run_manifold_gen(PhysicsWorld& world)
{
    // The engine reallocates its SDF buffer as bodies are added
    if (engine.sdf_data_buf.buffer != bound_sdf_buf) {
        DescriptorWriter w;
        w.write_buffer(1, engine.sdf_data_buf.buffer, engine.cap_sdf_floats * sizeof(float), 0,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        w.update_set(engine.engine_ref->_device, manifold_gen_desc);
        bound_sdf_buf = engine.sdf_data_buf.buffer;
    }

    auto* body_info_ptr = static_cast<GPUBodyInfo*>(body_info_buf.info.pMappedData);
    auto* vert_ptr      = static_cast<glm::vec2*>(body_verts_buf.info.pMappedData);
    auto* pair_ptr      = static_cast<GPUPair*>(pair_buf.info.pMappedData);
    uint32_t pair_count = 0;
    uint32_t vert_count = 0;

    for (uint32_t i = 0; i < (uint32_t)world.bodies.size(); i++) {
        if (i >= MAX_GPU_BODIES) break;
        const RigidBody& rb = world.bodies[i];
        uint32_t sdf_offset = i < engine.body_draw_info.size() ? engine.body_draw_info[i].sdf_offset : 0u;

        uint32_t edge_count = 0;
        if (world.active[i] && vert_count + rb.shape.size() <= MAX_GPU_VERTS) {
            edge_count = (uint32_t)rb.shape.size();
            std::memcpy(vert_ptr + vert_count, rb.shape.data(), edge_count * sizeof(glm::vec2));
        }
        body_info_ptr[i] = {
            glm::vec2(rb.position),
            rb.position.z,
            vert_count,
            edge_count,
            sdf_offset,
            rb.sdf_w,
            rb.sdf_h,
            rb.com_local,
        };
        vert_count += edge_count;
    }

    for (const auto& f : forces) {
        if (!f->is_contact() || pair_count >= MAX_GPU_PAIRS) continue;
        pair_ptr[pair_count++] = { f->bodyA, f->bodyB };
    }

    world.stats.num_contacts = 0;
    if (pair_count > 0) {
        *static_cast<uint32_t*>(counter_buf.info.pMappedData) = 0u;

        struct MgenPC { uint32_t pair_count; uint32_t max_contacts; float sdf_scale; }
            pc { pair_count, MAX_GPU_CONTACTS, (float)SDF_SCALE };

        engine.engine_ref->immediate_submit([&, pc](VkCommandBuffer icmd) {
            vkCmdBindPipeline(icmd, VK_PIPELINE_BIND_POINT_COMPUTE, manifold_gen_pl.pipeline);
            vkCmdBindDescriptorSets(icmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                manifold_gen_pl.layout, 0, 1, &manifold_gen_desc, 0, nullptr);
            vkCmdPushConstants(icmd, manifold_gen_pl.layout,
                VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(icmd, (pair_count + 63) / 64, 1, 1);
        });

        uint32_t num_contacts = std::min(
            *static_cast<uint32_t*>(counter_buf.info.pMappedData),
            MAX_GPU_CONTACTS);

        auto* contacts = static_cast<GPUContact*>(contact_buf.info.pMappedData);
        for (uint32_t ci = 0; ci < num_contacts; ci++) {
            const GPUContact& gc = contacts[ci];
            uint64_t key = ((uint64_t)gc.body_a << 32) | gc.body_b;
            world.contacts[key].push_back({ gc.world_pt, gc.normal, gc.depth });
        }

        world.stats.num_contacts = num_contacts;
    }

    world.stats.gpu_pairs = pair_count;
    world.stats.gpu_verts = vert_count;
}

void AvbdBackend::warm_start()
{
    std::for_each(std::execution::par, forces.begin(), forces.end(),
        [&](std::unique_ptr<Force>& f) {
            // Joint forces are owned by sync_joints() and only exist while their bodies do
            if (!f->initialize()) { if (f->is_contact()) f.reset(); return; }
            for (int i = 0; i < f->rows(); i++) {
                if (postStabilize) {
                    f->penalty[i] = std::clamp(f->penalty[i] * gamma, AVBD_PENALTY_MIN, AVBD_PENALTY_MAX);
                } else {
                    f->lambda[i]  = f->lambda[i] * alpha * gamma;
                    f->penalty[i] = std::clamp(f->penalty[i] * gamma, AVBD_PENALTY_MIN, AVBD_PENALTY_MAX);
                }
                f->penalty[i] = std::min(f->penalty[i], f->stiffness[i]);
            }
        });
    forces.erase(std::remove_if(forces.begin(), forces.end(),
        [](const std::unique_ptr<Force>& f) { return !f; }), forces.end());
}

void AvbdBackend::predict(PhysicsWorld& world, float dt)
{
    const float gravity = world.gravity;
    for (uint32_t i = 0; i < (uint32_t)world.bodies.size(); i++) {
        if (!world.active[i]) continue;
        RigidBody& rb = world.bodies[i];
        AvbdBody&  sb = solver_bodies[i];

        rb.velocity.z = std::clamp(rb.velocity.z, -50.f, 50.f);

        sb.inertial = rb.position + rb.velocity * dt;
        if (rb.inv_mass > 0.f)
            sb.inertial += glm::vec3(0.f, gravity, 0.f) * (dt * dt);

        glm::vec3 accel       = (rb.velocity - sb.prev_velocity) / dt;
        float     accelExt    = accel.y * (gravity < 0.f ? -1.f : 1.f);
        float     accelWeight = std::clamp(accelExt / std::abs(gravity), 0.f, 1.f);
        if (!std::isfinite(accelWeight)) accelWeight = 0.f;

        sb.initial  = rb.position;
        rb.position = rb.position + rb.velocity * dt;
        if (rb.inv_mass > 0.f)
            rb.position += glm::vec3(0.f, gravity, 0.f) * (accelWeight * dt * dt);
    }
}

void AvbdBackend::iterate(PhysicsWorld& world, float dt)
{
    auto& bodies = world.bodies;

    std::vector<std::vector<Force*>> body_forces(bodies.size());
    for (auto& f : forces) {
        body_forces[f->bodyA].push_back(f.get());
        if (f->bodyB < bodies.size())
            body_forces[f->bodyB].push_back(f.get());
    }

    uint32_t numColors = colors.empty() ? 1u : (max_color + 1u);
    std::vector<std::vector<uint32_t>> color_groups(numColors);
    for (uint32_t bi = 0; bi < (uint32_t)bodies.size(); bi++) {
        if (!world.active[bi] || bodies[bi].inv_mass == 0.f) continue;
        uint32_t c = colors.empty() || bi >= colors.size() ? 0u : colors[bi];
        if (c < numColors)
            color_groups[c].push_back(bi);
    }

    std::vector<glm::vec3> x_new(bodies.size());
    int totalIterations = iterations + (postStabilize ? 1 : 0);

    for (int it = 0; it < totalIterations; it++) {
        float currentAlpha = alpha;
        if (postStabilize)
            currentAlpha = (it < iterations) ? 1.f : 0.f;

        for (uint32_t c = 0; c < numColors; c++) {
            std::for_each(std::execution::par_unseq,
                color_groups[c].begin(), color_groups[c].end(),
                [&](uint32_t bi) {
                    RigidBody& rb = bodies[bi];

                    Mat3      lhs = mat3_diag(rb.mass, rb.mass, rb.inertia) / (dt * dt);
                    glm::vec3 rhs = lhs * (rb.position - solver_bodies[bi].inertial);

                    for (Force* f : body_forces[bi]) {
                        f->computeConstraint(currentAlpha);
                        f->computeDerivatives(bi);

                        for (int i = 0; i < f->rows(); i++) {
                            float lam       = std::isinf(f->stiffness[i]) ? f->lambda[i] : 0.f;
                            float force_val = std::clamp(f->penalty[i] * f->C[i] + lam,
                                                         f->fmin[i], f->fmax[i]);

                            Mat3 G = mat3_diag(glm::length(f->H[i].col(0)),
                                               glm::length(f->H[i].col(1)),
                                               glm::length(f->H[i].col(2))) * std::abs(force_val);

                            rhs += f->J[i] * force_val;
                            lhs += mat3_outer(f->J[i], f->J[i] * f->penalty[i]) + G;
                        }
                    }

                    x_new[bi] = rb.position - mat3_solve(lhs, rhs);
                });

            std::for_each(std::execution::par_unseq,
                color_groups[c].begin(), color_groups[c].end(),
                [&](uint32_t bi) {
                    bodies[bi].position = x_new[bi];
                });
        }

        if (it < iterations) {
            std::for_each(std::execution::par_unseq,
                forces.begin(), forces.end(),
                [&](const std::unique_ptr<Force>& f) {
                    f->computeConstraint(currentAlpha);
                    for (int i = 0; i < f->rows(); i++) {
                        float lam    = std::isinf(f->stiffness[i]) ? f->lambda[i] : 0.f;
                        f->lambda[i] = std::clamp(f->penalty[i] * f->C[i] + lam,
                                                  f->fmin[i], f->fmax[i]);

                        if (f->lambda[i] > f->fmin[i] && f->lambda[i] < f->fmax[i])
                            f->penalty[i] = std::min(f->penalty[i] + beta * std::abs(f->C[i]),
                                                     std::min(AVBD_PENALTY_MAX, f->stiffness[i]));
                    }
                });
        }

        if (it == iterations - 1) {
            for (uint32_t i = 0; i < (uint32_t)bodies.size(); i++) {
                if (!world.active[i]) continue;
                RigidBody& rb = bodies[i];
                solver_bodies[i].prev_velocity = rb.velocity;
                if (rb.inv_mass > 0.f)
                    rb.velocity = (rb.position - solver_bodies[i].initial) / dt;
            }
        }
    }
}

// Contacts whose normal force (|lambda[normal]|) exceeds a body's fracture_threshold
void AvbdBackend::detect_fractures(PhysicsWorld& world)
{
    for (auto& f : forces) {
        if (!f->is_contact()) continue;
        auto* m = static_cast<Manifold*>(f.get());
        if (m->numContacts == 0) continue;

        const RigidBody& ba = world.bodies[m->bodyA];
        const RigidBody& bb = world.bodies[m->bodyB];
        bool check_a = ba.fracture_threshold > 0.f && ba.inv_mass != 0.f;
        bool check_b = bb.fracture_threshold > 0.f && bb.inv_mass != 0.f;
        if (!check_a && !check_b) continue;

        for (int i = 0; i < m->numContacts; i++) {
            float fn = std::abs(m->lambda[i * 2 + 0]);
            if (fn < 1.f) continue;

            glm::vec2 rAW = glm::rotate(m->contacts[i].rA, ba.position.z);
            glm::vec2 contact_world = glm::vec2(ba.position) + rAW;

            if (check_a && fn > ba.fracture_threshold)
                world.pending_fractures.push_back({m->bodyA, contact_world, fn});
            if (check_b && fn > bb.fracture_threshold)
                world.pending_fractures.push_back({m->bodyB, contact_world, fn});
        }
    }
}
