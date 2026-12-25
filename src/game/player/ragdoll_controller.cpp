#include "ragdoll_controller.h"
#include <src/game/debug_draw.h>
#include <imgui.h>
#include <glm/gtx/rotate_vector.hpp>
#include <algorithm>
#include <cmath>
#include <fmt/core.h>
#include <tracy/Tracy.hpp>

using Limb  = RagdollController::Limb;
using Joint = RagdollController::Joint;

static const std::unordered_map<std::string, Limb> LIMB_FROM_ID = {
    { "torso",       Limb::Torso     }, { "head",        Limb::Head      },
    { "upper_arm_l", Limb::UpperArmL }, { "forearm_l",   Limb::ForearmL  }, { "hand_l", Limb::HandL },
    { "upper_arm_r", Limb::UpperArmR }, { "forearm_r",   Limb::ForearmR  }, { "hand_r", Limb::HandR },
    { "thigh_l",     Limb::ThighL    }, { "lower_leg_l", Limb::LowerLegL }, { "foot_l", Limb::FootL },
    { "thigh_r",     Limb::ThighR    }, { "lower_leg_r", Limb::LowerLegR }, { "foot_r", Limb::FootR },
};

static const std::unordered_map<std::string, Joint> JOINT_FROM_ID = {
    { "neck",       Joint::Neck      },
    { "shoulder_l", Joint::ShoulderL }, { "elbow_l", Joint::ElbowL }, { "wrist_l", Joint::WristL },
    { "shoulder_r", Joint::ShoulderR }, { "elbow_r", Joint::ElbowR }, { "wrist_r", Joint::WristR },
    { "hip_l",      Joint::HipL      }, { "knee_l",  Joint::KneeL  }, { "ankle_l", Joint::AnkleL },
    { "hip_r",      Joint::HipR      }, { "knee_r",  Joint::KneeR  }, { "ankle_r", Joint::AnkleR },
};

static constexpr float THIGH_LEN     = 8.f;
static constexpr float SHIN_LEN      = 8.f;
static constexpr float HIP_BELOW_COM = 8.f;
static constexpr float ANKLE_HEIGHT  = 1.5f;   
static constexpr float TOE_LEN       = 4.f;  
static constexpr float HEEL_LEN      = 2.f;
static constexpr float UPPER_ARM_LEN = 9.f;
static constexpr float FOREARM_LEN   = 5.f;
static constexpr float HAND_REACH    = 2.f;  

static constexpr float PI  = 3.14159265f;
static constexpr float TAU = 2.f * PI;

static float     wrap_angle(float a)      { return std::atan2(std::sin(a), std::cos(a)); }
static float     smooth01(float t)        { t = std::clamp(t, 0.f, 1.f); return t * t * (3.f - 2.f * t); }
static float     ramp(float x, float a, float b) { return smooth01((x - a) / std::max(b - a, 1e-3f)); }
static constexpr float MIN_TUCK    = 6.5f;    
static constexpr float TOUCHING    = 0.7f;   
static constexpr float STRIDE_HELD = 0.97f;  
static float     fract(float x)           { return x - std::floor(x); }
static float     approach(float x, float target, float step) { return x + std::clamp(target - x, -step, step); }
static float     mix_angle(float a, float b, float t)        { return a + wrap_angle(b - a) * t; }
static glm::vec2 limb_dir(float angle)    { return { -std::sin(angle), std::cos(angle) }; }
static float     angle_toward(glm::vec2 d) { return std::atan2(-d.x, d.y); }

static std::pair<float, float> two_bone_ik(glm::vec2 root, glm::vec2 target, float l1, float l2, float bend)
{
    glm::vec2 d    = target - root;
    float     dist = std::clamp(glm::length(d), std::abs(l1 - l2) + 0.05f, l1 + l2 - 0.02f);
    float     a    = std::acos(std::clamp((l1 * l1 + dist * dist - l2 * l2) / (2.f * l1 * dist), -1.f, 1.f));
    float     base = angle_toward(d);
    float     first = base + bend * a;
    glm::vec2 end   = limb_dir(base) * dist;
    return { first, angle_toward(end - limb_dir(first) * l1) };
}

void RagdollController::load_assets(const char* config_path)
{
    if (!config.load(config_path)) {
        fmt::print("[RagdollController] Failed to load character config: {}\n", config_path);
        return;
    }
    images.clear();
    for (const auto& [id, sprite] : config.limb_sprites)
        images[id] = load_body_image(("../" + sprite).c_str());
}

void RagdollController::spawn(PhysicsEngine& physics, ResiduaEngine& re, glm::vec2 pos)
{
    despawn();
    pe = &physics;
    muscles.fill({});
    legs.fill({});
    support.reset();
    facing_dir = travel_dir = 1.f;
    phase = lean = speed = 0.f;
    hold  = {};
    bounding = bound_landed = false;
    bounce = grade = air_pose = 0.f;
    air_stride = false;
    slope = air_time = fall_speed = crouch = brace = edge_dir = 0.f;
    moving = false;
    gait   = params.walk;

    auto offsets = config.compute_spawn_offsets();
    for (const auto& [id, sprite] : config.limb_sprites) {
        auto lit = LIMB_FROM_ID.find(id);
        auto oit = offsets.find(id);
        if (lit == LIMB_FROM_ID.end() || oit == offsets.end()) continue;
        Limb limb = lit->second;

        auto  dit     = config.limb_densities.find(id);
        float density = dit != config.limb_densities.end() ? dit->second : 1.f;

        RigidBody rb;
        rb.sprite = images.at(id);
        rb.compute_mass_properties(density);
        rb.generate_shape();
        rb.position        = glm::vec3(pos + oit->second, 0.f);
        rb.collision_layer = PLAYER_LAYER;
        rb.collision_mask  = PLAYER_MASK;
        bool foot   = limb == Limb::FootL || limb == Limb::FootR;
        rb.friction = foot ? 0.8f : 0.1f;   // shins and knees slide over edges instead of catching

        uint32_t body = pe->add_body(&re, std::move(rb));
        limbs[(size_t)limb]           = body;
        limb_generation[(size_t)limb] = pe->world.generation[body];
    }
    if (!is_valid()) return;

    for (const auto& [id, jc] : config.joints) {
        auto jit = JOINT_FROM_ID.find(id);
        auto pit = LIMB_FROM_ID.find(jc.parent_limb);
        auto cit = LIMB_FROM_ID.find(jc.child_limb);
        if (jit == JOINT_FROM_ID.end() || pit == LIMB_FROM_ID.end() || cit == LIMB_FROM_ID.end()) continue;
        if (!limb_ok(pit->second) || !limb_ok(cit->second)) continue;

        Muscle& m   = muscles[(size_t)jit->second];
        m.parent    = pit->second;
        m.child     = cit->second;
        m.limited   = jc.angle_max - jc.angle_min < 6.2f;
        m.limit_min = jc.angle_min;
        m.limit_max = jc.angle_max;

        JointDef def;
        def.type         = JointType::Revolute;
        def.body_a       = limbs[(size_t)m.parent];
        def.body_b       = limbs[(size_t)m.child];
        def.anchor_a     = jc.attach_parent;
        def.anchor_b     = jc.attach_child;
        def.enable_limit = m.limited;
        def.limit_min    = m.limit_min;
        def.limit_max    = m.limit_max;
        m.hinge = pe->add_joint(def);

        def.type         = JointType::Muscle;
        def.enable_limit = false;
        m.spring = pe->add_joint(def);
    }

    for (size_t j = 0; j < JOINT_COUNT; j++) {
        Muscle& m = muscles[j];
        if (!m.hinge) continue;
        glm::vec2 pivot = anchor((Joint)j);
        Limb      limb  = m.child;
        for (bool more = true; more;) {
            const RigidBody& rb = pe->world.bodies[body(limb)];
            glm::vec2        r  = glm::vec2(rb.position) - pivot;
            m.limb_inertia += rb.inertia + rb.mass * glm::dot(r, r);
            more = false;
            for (const Muscle& next : muscles)
                if (next.hinge && next.parent == limb) { limb = next.child; more = true; break; }
        }
    }

    JointDef up;
    up.type   = JointType::AngleSpring;
    up.body_a = body(Limb::Torso);
    upright   = pe->add_joint(up);

    // far limbs, then the body, then near limbs
    int layer = 1;
    for (const auto& id : config.draw_order) {
        if (id == "torso") layer = 2;
        auto lit = LIMB_FROM_ID.find(id);
        if (lit != LIMB_FROM_ID.end() && limb_ok(lit->second))
            pe->world.bodies[body(lit->second)].draw_layer = layer;
        if (id == "head") layer = 3;
    }
}

void RagdollController::despawn()
{
    if (pe) {
        for (Muscle& m : muscles) {
            pe->remove_joint(m.hinge);
            pe->remove_joint(m.spring);
        }
        pe->remove_joint(upright);
        for (Leg& leg : legs) pe->remove_joint(leg.pin);
        for (size_t i = 0; i < LIMB_COUNT; i++)
            if (limb_ok((Limb)i)) pe->remove_body(limbs[i]);
    }
    muscles.fill({});
    upright = {};
    limbs.fill(INVALID);
    support.reset();
}

bool RagdollController::limb_ok(Limb l) const
{
    uint32_t id = limbs[(size_t)l];
    return id != INVALID && pe->body_valid(id) && pe->world.generation[id] == limb_generation[(size_t)l];
}

glm::vec2 RagdollController::limb_point(Limb l, glm::vec2 local) const
{
    return pe->get_position(body(l)) + glm::rotate(local, pe->get_rotation(body(l)));
}

float RagdollController::angle_of(Limb l) const { return pe->get_rotation(body(l)); }

glm::vec2 RagdollController::anchor(Joint j, bool on_child) const
{
    const Muscle& m = muscles[(size_t)j];
    if (!pe->joint_valid(m.hinge)) return position();
    const JointDef& def = pe->joint_def(m.hinge);
    return on_child ? limb_point(m.child, def.anchor_b) : limb_point(m.parent, def.anchor_a);
}

glm::vec2 RagdollController::position() const { return pe->get_position(body(Limb::Torso)); }

glm::vec2 RagdollController::velocity() const
{
    glm::vec2 p {};
    float     mass = 0.f;
    for (size_t i = 0; i < LIMB_COUNT; i++) {
        if (!limb_ok((Limb)i)) continue;
        const RigidBody& rb = pe->world.bodies[limbs[i]];
        p    += rb.mass * glm::vec2(rb.velocity);
        mass += rb.mass;
    }
    return mass > 0.f ? p / mass : p;
}

float RagdollController::total_mass() const
{
    float mass = 0.f;
    for (size_t i = 0; i < LIMB_COUNT; i++)
        if (limb_ok((Limb)i)) mass += pe->world.bodies[limbs[i]].mass;
    return mass;
}

// Aim a muscle at the angle between two world-space limb angles
void RagdollController::set_muscle(Joint j, float parent_angle, float child_angle, float dt)
{
    Muscle& m = muscles[(size_t)j];
    if (!pe->joint_valid(m.spring)) return;

    float target = wrap_angle(parent_angle - child_angle);
    if (m.limited) {
        float lo = facing_dir > 0.f ? m.limit_min : -m.limit_max;
        float hi = facing_dir > 0.f ? m.limit_max : -m.limit_min;
        target = std::clamp(target, lo, hi);
    }
    float rate = m.fresh ? 0.f : wrap_angle(target - m.target) / dt;
    m.rate    += 0.4f * (std::clamp(rate, -30.f, 30.f) - m.rate);
    m.target   = target;
    m.fresh    = false;

    // A damped spring trails a moving target by a fixed time; aim ahead by that much
    bool  leg  = j >= Joint::HipL;
    float hz   = leg ? params.leg_hertz : j == Joint::Neck ? params.neck_hertz : params.arm_hertz;
    float lag  = 2.f * params.muscle_damping / (TAU * std::max(hz, 0.1f));
    float lead = std::clamp(m.rate * lag, -0.4f, 0.4f);
    pe->set_joint_target_angle(m.spring, wrap_angle(target + lead));
}

void RagdollController::tune_muscles()
{
    for (size_t j = 0; j < JOINT_COUNT; j++) {
        Muscle& m = muscles[j];
        if (!pe->joint_valid(m.spring)) continue;
        bool  leg   = (Joint)j >= Joint::HipL;
        bool  neck  = (Joint)j == Joint::Neck;
        float hz    = leg ? params.leg_hertz : neck ? params.neck_hertz : params.arm_hertz;
        float accel = leg ? params.leg_max_accel : params.arm_max_accel;
        float own   = pe->joint_angular_mass(m.spring);
        float ratio = own > 0.f ? std::sqrt(std::max(m.limb_inertia / own, 1.f)) : 1.f;
        pe->set_joint_spring(m.spring, hz * ratio, params.muscle_damping * ratio, accel * m.limb_inertia);
    }
}

// Turn around by mirroring the body about its vertical axis, joints and momentum included
// TODO: figure out an alternative to this system, which can cause clipping
void RagdollController::turn(float dir)
{
    if (dir == facing_dir) return;
    facing_dir = dir;
    for (Leg& leg : legs) {
        pe->remove_joint(leg.pin);
        leg.pin = {};
    }
    float cx = position().x;
    float vx = velocity().x;

    for (size_t i = 0; i < LIMB_COUNT; i++) {
        if (!limb_ok((Limb)i)) continue;
        RigidBody& rb = pe->world.bodies[limbs[i]];
        rb.position.x = 2.f * cx - rb.position.x;
        rb.position.z = -rb.position.z;
        rb.velocity.x = 2.f * vx - rb.velocity.x;
        rb.velocity.z = -rb.velocity.z;
        pe->mirror_body_x(limbs[i]);
        if      (rb.draw_layer == 1) rb.draw_layer = 3;
        else if (rb.draw_layer == 3) rb.draw_layer = 1;
    }
    for (Muscle& m : muscles) {
        for (JointId id : { m.hinge, m.spring }) {
            if (!pe->joint_valid(id)) continue;
            JointDef& def  = pe->world.joint(id).def;
            def.anchor_a.x = -def.anchor_a.x;
            def.anchor_b.x = -def.anchor_b.x;
            def.target_angle = -def.target_angle;
            std::swap(def.limit_min, def.limit_max);
            def.limit_min = -def.limit_min;
            def.limit_max = -def.limit_max;
        }
        m.target = -m.target;
        m.rate   = -m.rate;
    }
    lean     = -lean;

    // change footing
    for (int i = 0; i < 2; i++) {
        Leg& leg = legs[i];
        leg.lift_off.x = -leg.lift_off.x;
        if (!leg.planted) continue;
        leg.planted = false;
        Joint     ankle = i == 0 ? Joint::AnkleL : Joint::AnkleR;
        glm::vec2 hip   = anchor(i == 0 ? Joint::HipL : Joint::HipR);
        if (auto hit = foothold_at(anchor(ankle, true).x, hip)) {
            leg.plant   = attach(*hit);
            leg.planted = true;
        }
    }
}

std::optional<RaycastHit> RagdollController::ground_below(glm::vec2 from, float max_dist) const
{
    auto hit = pe->raycast(from, { 0.f, 1.f }, max_dist, PLAYER_MASK);
    if (hit && -hit->normal.y < std::cos(params.max_slope)) return std::nullopt;
    return hit;
}

std::optional<RaycastHit> RagdollController::foothold_at(float x, glm::vec2 hip) const
{
    // raycast to find foot goal
    float base_y = support ? support->point.y : hip.y + gait.hip_height + ANKLE_HEIGHT;
    float eye_y  = std::max(base_y - params.step_max_rise - 1.f, hip.y);
    float dx     = x - hip.x;
    if (std::abs(dx) > 0.1f) {
        float dir = dx > 0.f ? 1.f : -1.f;
        if (auto wall = pe->raycast({ hip.x, eye_y }, { dir, 0.f }, std::abs(dx) + 3.f, PLAYER_MASK))
            x = hip.x + dir * std::max(wall->distance - 3.f, 0.f);
    }
    float depth = hip.y + THIGH_LEN + SHIN_LEN + ANKLE_HEIGHT + params.ride_grip - eye_y;
    auto  hit   = ground_below({ x, eye_y }, depth);
    if (!hit) return hit;

    for (float dx : { facing_dir * TOE_LEN, -facing_dir * HEEL_LEN }) {
        auto edge = ground_below({ x + dx, eye_y }, depth);
        if (!edge) continue;
        float level = hit->point.y - dx * hit->normal.x / hit->normal.y;   
        if (edge->point.y > level - 1.5f) continue;
        auto up = ground_below({ x + 1.5f * dx, eye_y }, depth);
        if (up && std::abs(up->point.x - hip.x) < 0.75f * (THIGH_LEN + SHIN_LEN)) return up;
        float dir  = dx > 0.f ? 1.f : -1.f;
        auto  face = pe->raycast(hit->point - glm::vec2(0.f, 1.f), { dir, 0.f }, std::abs(dx), PLAYER_MASK);
        auto  back = face ? ground_below({ x - dir * (std::abs(dx) - face->distance), eye_y }, depth) : std::nullopt;
        if (back) return back;
    }
    return hit;
}

// Like foothold_at, but when there's nothing there (the edge of a ledge) settles for the closest ground to it
std::optional<RaycastHit> RagdollController::foothold_near(float x, glm::vec2 hip) const
{
    if (auto hit = foothold_at(x, hip)) return hit;
    for (float d = 1.5f; d <= 9.f; d += 1.5f)
        for (float side : { edge_dir != 0.f ? edge_dir : -travel_dir, edge_dir != 0.f ? -edge_dir : travel_dir })
            if (auto hit = foothold_at(x + side * d, hip)) return hit;
    return std::nullopt;
}

RagdollController::GroundPoint RagdollController::attach(const RaycastHit& hit) const
{
    float     a = pe->get_rotation(hit.body_id);
    return { hit.body_id, pe->world.generation[hit.body_id],
             glm::rotate(hit.point - pe->get_position(hit.body_id), -a), glm::rotate(hit.normal, -a) };
}

bool RagdollController::resolve(const GroundPoint& g, glm::vec2& point, glm::vec2& normal) const
{
    if (g.body == INVALID || !pe->body_valid(g.body) || pe->world.generation[g.body] != g.generation) return false;
    float a = pe->get_rotation(g.body);
    point   = pe->get_position(g.body) + glm::rotate(g.local, a);
    normal  = glm::rotate(g.local_normal, a);
    return true;
}

void RagdollController::find_support()
{
    bool      had  = support.has_value();
    glm::vec2 pos  = position();
    float     hang = HIP_BELOW_COM + params.stand_hip_height + ANKLE_HEIGHT;
    float     reach = hang + (had ? params.ride_grip + (moving ? running * gait.bob : 0.f) : 0.f);

    auto height_here = [&](const RaycastHit& h) { return h.point.y - (pos.x - h.point.x) * h.normal.x / h.normal.y; };
    std::optional<RaycastHit> best;
    float best_dx = 0.f;
    edge_dir = 0.f;
    for (float dx : { 0.f, -3.f, 3.f }) {
        glm::vec2 from { pos.x + dx, pos.y + 4.f };
        auto hit = ground_below(from, reach - 4.f);
        if (hit) hit->point = { pos.x, height_here(*hit) };
        if (hit && (!best || hit->point.y < best->point.y - 0.01f)) { best = hit; best_dx = dx; }
        if (dx == 0.f && !hit) edge_dir = 1.f;  
    }

    edge_dir = (best && edge_dir != 0.f) ? (best_dx > 0.f ? 1.f : -1.f) : 0.f;

    if (best) {
        float ahead = travel_dir * std::min(4.f + 0.08f * std::abs(speed), 14.f);
        if (moving) {
            glm::vec2 hip = pos + glm::vec2(0.f, HIP_BELOW_COM);
            float     eye = std::max(best->point.y - params.step_max_rise - 1.f, hip.y);
            bool      blocked = pe->raycast({ pos.x, eye }, { ahead > 0.f ? 1.f : -1.f, 0.f },
                                            std::abs(ahead), PLAYER_MASK).has_value();
            auto      hit = blocked ? std::nullopt : ground_below({ pos.x + ahead, eye }, best->point.y - eye);
            if (hit) {
                float here = height_here(*hit), climb = grade * travel_dir;
                if (climb > 0.15f) here = std::max(here, hit->point.y + std::abs(ahead) * climb);
                best->point.y = std::min(best->point.y, here);
            }
        }
    }

    support     = best;
    support_vel = {};
    if (support) {
        const RigidBody& g = pe->world.bodies[support->body_id];
        glm::vec2        r = support->point - glm::vec2(g.position);
        support_vel = glm::vec2(g.velocity) + g.velocity.z * glm::vec2(-r.y, r.x);
    }
}

// convert terrain into a line to make for easy step prediction (especially with slopes)
// TODO: use alternate system in future
std::optional<glm::vec2> RagdollController::terrain_line() const
{
    constexpr int   N       = 7;
    constexpr float SPACING = 2.5f;
    float x[N], y[N], mean = 0.f, rise = 0.f, spread = 0.f;
    glm::vec2 pos = position();
    for (int i = 0; i < N; i++) {
        x[i] = (i - N / 2) * SPACING;
        auto hit = ground_below({ pos.x + x[i], pos.y + 4.f }, support->point.y - pos.y + 12.f);
        if (!hit || hit->distance < 0.1f) return std::nullopt;
        y[i]  = hit->point.y;
        mean += y[i] / N;
    }
    for (int i = 0; i < N; i++) {
        rise   += x[i] * (y[i] - mean);
        spread += x[i] * x[i];
    }
    float tilt = rise / spread;
    for (int i = 0; i < N; i++)
        if (std::abs(y[i] - mean - tilt * x[i]) > 2.f) return std::nullopt;
    return glm::vec2(mean, -tilt);
}

void RagdollController::drive_body(float dt, bool controls)
{
    float     input = controls ? move_input : 0.f;
    glm::vec2 vel   = velocity();
    float     mass  = total_mass();
    float     g     = pe->world.gravity;

    speed = vel.x - support_vel.x;
    float top_speed = walk_input ? params.walk.speed : params.run.speed;
    if (input * facing_dir < 0.f) top_speed *= walk_input ? 1.f : params.backward_scale;
    auto line = support && moving ? terrain_line() : std::nullopt;
    grade += ((line ? line->y : slope) - grade) * std::min((line ? 25.f : 8.f) * dt, 1.f);
    if (support) {
        ground_y += (support_vel.y - speed * grade) * dt;
        float level = line ? line->x : support->point.y;
        float off   = level - ground_y;
        ground_y  = std::abs(off) > 3.f || !moving ? level : ground_y + off * std::min(20.f * dt, 1.f);
    }
    float steep = std::sin(std::atan(grade)) * (input > 0.f ? 1.f : -1.f);
    top_speed *= std::cos(std::atan(grade)) *
                 (1.f - (steep > 0.f ? params.uphill_slowdown : params.downhill_slowdown) * std::abs(steep));
    if (steep < 0.f) top_speed *= 1.f - 0.35f * ramp(std::abs(grade), 0.7f, 1.1f);
    pace = top_speed;
    float want = input * top_speed;
    if (input != 0.f || !support || std::abs(speed) > 30.f) {
        hold = {};
    } else if (edge_dir != 0.f) {
        want = edge_dir * params.edge_shuffle;
        hold = {};
    } else {
        glm::vec2 at {}, n {};
        float     off = resolve(hold, at, n) ? at.x - position().x : 1e9f;
        if (std::abs(off) < 5.f)           want = off * 5.f;
        else if (std::abs(speed) < 6.f)    hold = attach(*support);
    }

    // Only a foot on the ground can change the speed
    bool  footing = leg_pushing(true) || leg_pushing(false);
    float accel   = footing ? std::clamp((want - speed) * params.drive_gain, -params.leg_accel, params.leg_accel) : 0.f;
    leg_push = {};

    // Lean into the run and into acceleration
    float want_lean = travel_dir * ramp(std::abs(speed), params.walk.speed, params.run.speed) * params.run.lean
                    + 0.08f * accel / 500.f;
    want_lean += slope * params.slope_lean / std::sqrt(1.f + slope * slope) * (moving ? 1.f : 0.4f);
    if (!support) want_lean *= 0.5f;
    lean = approach(lean, want_lean, 2.5f * dt);

    if (pe->joint_valid(upright)) {
        float inertia = pe->joint_angular_mass(upright);
        float scale   = support ? 1.f : params.air_upright_scale;
        float limb_inertia = inertia + muscles[(size_t)Joint::HipL].limb_inertia
                                     + muscles[(size_t)Joint::HipR].limb_inertia;
        float ratio = inertia > 0.f ? std::sqrt(limb_inertia / inertia) : 1.f;
        pe->set_joint_target_angle(upright, lean);
        float firm = support ? 1.8f : 1.f;
        pe->set_joint_spring(upright, params.upright_hertz * scale * ratio * firm, params.upright_damping * ratio,
                             params.upright_max_accel * scale * limb_inertia * (firm > 1.f ? 5.f : 1.f));
    }

    if (!support) return;
    // bounce from run as spring force on hips
    hips         = moving ? gait.hip_height + gait.bob * (1.f - bounce) * (1.f - running) * std::cos(2.f * TAU * (phase - 0.5f * gait.duty)) *
                                              (gait.duty > 0.5f ? 1.f : -1.f)
                          : params.stand_hip_height;
    // Going down, the leading leg has to reach
    float reach_down = !moving ? 0.5f : slope * travel_dir > 0.f ? 0.2f
                     : 1.f - 0.5f * ramp(std::abs(speed), params.walk.speed, 0.5f * params.run.speed);

    float low = moving ? std::min(hips, 12.f) : 0.f;
    hips = std::max(hips - std::min(std::abs(slope), 1.f) * params.slope_crouch * reach_down, low) - crouch;
    // steep hills need taller angle
    if (moving) hips += 2.5f * running * ramp(grade * travel_dir, 0.3f, 0.9f);
    float height = ground_y - position().y;
    float target = HIP_BELOW_COM * std::cos(lean) + hips + ANKLE_HEIGHT;
    float omega  = TAU * params.ride_hertz;

    // On a slope, following the ground already means moving up or down
    float ground_vy = support_vel.y - speed * (moving ? grade : slope);
    float rise   = -(pe->get_velocity(body(Limb::Torso)).y - ground_vy);
    // Bounding rides the same spring along a smooth rise and fall
    glm::vec3 curve = bound_curve() + (moving ? stride_curve() : glm::vec3(0.f));
    float up     = g + curve.z + omega * omega * (target + curve.x - height)
                 - 2.f * params.ride_damping * omega * (rise - curve.y);

    // movement from each step
    float most = params.ride_max_accel;
    if (moving && running > 0.f && gait.duty < 0.45f)
        for (bool left : { true, false }) {
            float p = fract(phase + (left ? 0.f : 0.5f));
            if (!leg_pushing(left) || p >= gait.duty) continue;
            float v         = std::max(std::abs(speed), 12.f);
            float left_over = (gait.duty - p) * gait.cycle * stance / v;
            glm::vec2 foot {}, normal {};
            if (resolve(legs[left ? 0 : 1].plant, foot, normal)) {
                glm::vec2 to_hip = anchor(left ? Joint::HipL : Joint::HipR) - (foot + normal * ANKLE_HEIGHT);
                float     full   = THIGH_LEN + SHIN_LEN;
                float     behind = std::sqrt(std::max(full * full - to_hip.y * to_hip.y, 0.f));
                left_over = std::min(left_over, std::max(behind - to_hip.x * travel_dir, 0.f) / v);
            }
            float leave     = take_off_speed() + std::clamp(params.push_height * (target - height), 0.f, 40.f);
            float push      = g + 2.f * (leave - rise) / std::max(left_over, dt);
            up   = glm::mix(up, push, ramp(running, 0.1f, 0.5f));
            most = glm::mix(most, params.jump_max_accel, ramp(running, 0.1f, 0.5f));
            break;
        }
    if (moving && gait.duty < 0.45f && !leg_pushing(true) && !leg_pushing(false))
        up *= 1.f - ramp(running, 0.1f, 0.5f);
    up = std::clamp(up, 0.f, g + most);

    // A foot needs weight on it to push sideways
    up = std::max(up, std::min(std::abs(accel) / std::max(params.foot_grip, 0.1f), 0.8f * g));
    float side   = params.foot_grip * up;
    float across = std::clamp(accel, -side, side);
    if (moving && travel_dir == facing_dir)
        up += std::max(grade * travel_dir, 0.f) * std::max(across * travel_dir, 0.f);
    leg_push = mass * glm::vec2(across, -up);
}

void RagdollController::update_gait(float dt)
{
    float v = std::abs(speed);
    float t = ramp(v, params.walk.speed, params.run.speed);
    float hill = walk_input || move_input * travel_dir <= 0.f ? 0.f : travel_dir != facing_dir ? 1.f : ramp(std::abs(grade), 0.1f, 0.3f);
    if (hill > 0.f && pace > params.walk.speed)
        t = std::max(t, hill * ramp(v, params.walk.speed, 0.9f * pace));
    const Gait& a = params.walk;
    const Gait& b = params.run;
    gait = { v, glm::mix(a.cycle, b.cycle, t), glm::mix(a.duty, b.duty, t), glm::mix(a.hip_height, b.hip_height, t),
             glm::mix(a.foot_lift, b.foot_lift, t), glm::mix(a.bob, b.bob, t), glm::mix(a.lean, b.lean, t) };

    reach   = glm::mix(1.f, params.front_reach, t);
    running = t;
    gait.cycle *= glm::mix(1.f, std::clamp(std::sqrt(v / params.run.speed), 0.6f, 1.f), hill);
    gait.cycle *= 1.f - params.slope_stride * std::clamp(-slope * travel_dir, 0.f, 1.f);
    if (slope * travel_dir < 0.f) gait.foot_lift *= 1.f - 0.5f * std::min(std::abs(slope), 1.f);

    bound_landed = false;
    bool was_moving = moving;
    if (!support) {
        // Ran off an edge
        if (was_moving && t > 0.15f && move_input * travel_dir > 0.f) {
            air_stride = true;
            air_left   = bounding ? bound_left : phase >= 0.5f;
        }
        if (move_input * travel_dir <= 0.f) air_stride = false;
    }
    air_pose = approach(air_pose, air_stride ? 1.f : 0.f, (air_stride ? 8.f : 4.f) * dt);
    bool pushing    = move_input != 0.f &&
                      !pe->raycast(position(), { move_input > 0.f ? 1.f : -1.f, 0.f }, 18.f, PLAYER_MASK).has_value();
    moving = support && (v > (was_moving ? 8.f : 14.f) || (pushing && v > 4.f));
    if (move_input != 0.f && v < 40.f) travel_dir = move_input > 0.f ? 1.f : -1.f;
    else if (v > 2.f) travel_dir = speed > 0.f ? 1.f : -1.f;

    bool resume = support && air_stride && moving;
    if (resume) {
        phase = fract(STRIDE_HELD - (air_left ? 0.f : 0.5f));
        wait_time = 0.f;
        for (Leg& leg : legs) leg.stepping = false;
    } else if (moving && !was_moving) {
        float l = anchor(Joint::AnkleL, true).x, r = anchor(Joint::AnkleR, true).x;
        bool  left_first = (l - r) * travel_dir < 0.f;
        phase = fract(gait.duty + (left_first ? 0.f : 0.5f));
        stance = 1.f;
        wait_time = 0.f;
        for (Leg& leg : legs) leg.stepping = false;
    }
    float drop    = -slope * travel_dir;
    bool  descend = moving && t > 0.15f && gait.duty < 0.45f && move_input * travel_dir > 0.f;
    bounce = approach(bounce, descend ? ramp(drop, params.bound_min_slope, params.bound_min_slope + 0.15f) : 0.f, 3.f * dt);

    if (support) air_stride = false;
    if (bounding) {
        update_bound(dt);
    } else if (moving) {
        float before = phase;
        bool  down_now = fract(2.f * phase) * 0.5f < gait.duty;
        float want_rate = down_now ? 1.f : jump_swing_rate();
        swing_rate = down_now ? 1.f : approach(swing_rate, glm::mix(1.f, want_rate, running), 12.f * dt);
        phase = fract(phase + swing_rate * std::max(v, 12.f) * dt / std::max(gait.cycle * (down_now ? stance : 1.f), 1.f));

        bool waiting = false;
        for (bool left : { true, false }) {
            if (legs[left ? 0 : 1].planted) continue;
            float offset = left ? 0.f : 0.5f;
            float was = fract(before + offset), now = fract(phase + offset);
            if (was <= 0.5f || (now < STRIDE_HELD && now > 0.5f)) continue;
            waiting = true;
            if (wait_time > 0.2f && ground_ahead(left)) {
                Leg& leg = legs[left ? 0 : 1];
                if (auto hit = foothold_at(anchor(left ? Joint::AnkleL : Joint::AnkleR, true).x, anchor(left ? Joint::HipL : Joint::HipR))) {
                    leg.plant   = attach(*hit);
                    leg.planted = true;
                    leg.swing   = 0.f;
                }
                stance  = 1.f;
                waiting = false;
                continue;
            }
            phase = fract(std::max(was, STRIDE_HELD) - offset);
        }
        wait_time = waiting ? wait_time + dt : 0.f;

        if (descend && drop > params.bound_min_slope && params.bound_time > 0.f)
            for (bool left : { true, false }) {
                float offset = left ? 0.f : 0.5f;
                if (fract(before + offset) < gait.duty && fract(phase + offset) >= gait.duty) {
                    begin_bound(!left);
                    break;
                }
            }
    }

    // Wherever a foot coming forward meets the ground, that's where it lands
    if (moving)
        for (bool left : { true, false }) {
            float p = fract(phase + (left ? 0.f : 0.5f));
            // Not while it is still coming through under the body, or it would trip
            if (legs[left ? 0 : 1].planted || p < std::max(0.5f + gait.duty * running, gait.duty + 0.5f * (1.f - gait.duty))) continue;
            float ahead = (anchor(left ? Joint::AnkleL : Joint::AnkleR, true).x - anchor(left ? Joint::HipL : Joint::HipR).x) * travel_dir;
            // On a hill, the toes can brush the ground while the leg is still folded. That's not a step yet
            float through = std::max(0.88f * running * ramp(grade * travel_dir, 0.1f, 0.3f), 0.94f * bounce);
            // Unless the body is about to run into a steep one: then any foot will do
            bool low = grade * travel_dir > 0.4f && ground_y - anchor(left ? Joint::HipL : Joint::HipR).y < 10.f;
            if (!low && (p < through || (p <= 0.93f && ahead < 0.8f * land_distance() * running))) continue;
            // Mid-swing it has to really hit something; at the end, close is close enough
            if (ahead > 0.f && foot_touch(left, p > 0.93f ? TOUCHING : 0.2f)) { touch_down(left); break; }
        }
}

std::optional<RagdollController::GroundPoint> RagdollController::foot_touch(bool left, float tolerance) const
{
    // On a steep climb the hill passes quickly under the foot, or over it
    float     UP    = moving && grade * travel_dir > 0.4f ? 12.f : 4.f;
    glm::vec2 ankle = anchor(left ? Joint::AnkleL : Joint::AnkleR, true);
    float     a     = angle_of(left ? Limb::FootL : Limb::FootR);
    glm::vec2 toe   = ankle + glm::rotate(glm::vec2(facing_dir * TOE_LEN, 0.f), a);
    for (glm::vec2 p : { ankle, toe }) {
        auto hit = ground_below(p - glm::vec2(0.f, UP), UP + ANKLE_HEIGHT + tolerance);
        if (!hit) continue;
        // Toes first: the foot rolls down flat onto whatever is under the heel, unless that's a drop
        glm::vec2 from = p;
        if (p != ankle)
            if (auto heel = ground_below(ankle - glm::vec2(0.f, UP), UP + ANKLE_HEIGHT + TOE_LEN)) {
                hit  = heel;
                from = ankle;
            }
        // Pin it where it is now, only settling onto the surface
        hit->point = ankle + (hit->point - from) + glm::vec2(-hit->normal.x * ANKLE_HEIGHT, 0.f);
        hit->point.y += hit->normal.x * ANKLE_HEIGHT * hit->normal.x / hit->normal.y;
        return attach(*hit);
    }
    return std::nullopt;
}

void RagdollController::touch_down(bool left)
{
    Leg& leg    = legs[left ? 0 : 1];
    leg.plant   = *foot_touch(left, TOUCHING);
    leg.planted = true;
    leg.swing   = 0.f;

    // It leaves the ground as far behind the hip as planned, however far ahead it came down
    float ground = std::max(gait.duty * gait.cycle, 1.f);
    float ahead  = (anchor(left ? Joint::AnkleL : Joint::AnkleR, true).x - anchor(left ? Joint::HipL : Joint::HipR).x) * travel_dir;
    float behind = ground * (1.f - 0.5f * reach);
    stance       = glm::mix(1.f, std::clamp((ahead + behind) / ground, 0.5f, 1.4f), running);

    phase        = fract(1.f - (left ? 0.f : 0.5f));
    bound_landed = bounding;
    bounding     = false;
    wait_time    = 0.f;
}

// As far as the gait wants, but no further than a straight leg can touch the ground from this height.
// Downhill the ground ahead is lower, so the leg has to point more straight down to meet it
float RagdollController::land_distance() const
{
    float want = 0.5f * gait.duty * gait.cycle * reach +
                 reach * params.downhill_reach * std::clamp(-slope * travel_dir, 0.f, 1.f);
    float leg  = THIGH_LEN + SHIN_LEN - 0.3f;
    float h    = std::min(hips - 0.5f, leg);
    float drop = -grade * travel_dir;
    float far_ = (std::sqrt(h * h * drop * drop + (1.f + drop * drop) * (leg * leg - h * h)) - h * drop) / (1.f + drop * drop);
    return std::min(want, far_);
}

bool RagdollController::ground_ahead(bool left) const
{
    glm::vec2 hip  = anchor(left ? Joint::HipL : Joint::HipR);
    float     step = 0.5f * gait.duty * gait.cycle * reach;
    float     drop = std::max(-slope * travel_dir, 0.f) * step;   // a slope going down isn't an edge
    return ground_below({ hip.x + travel_dir * step, hip.y }, gait.hip_height + ANKLE_HEIGHT + drop + params.ride_grip).has_value() ||
           pe->raycast(hip, { travel_dir, 0.f }, step, PLAYER_MASK).has_value();
}

void RagdollController::begin_bound(bool lead_left)
{
    bounding   = true;
    bound_left = lead_left;
    bound_age  = 0.f;
}

float RagdollController::bound_length() const
{
    return params.bound_time * glm::mix(0.4f, 1.f, ramp(-grade * travel_dir, 0.05f, 0.5f));
}

void RagdollController::update_bound(float dt)
{
    if (!support || !moving) { bounding = false; return; }
    bound_age += dt;

    // The front leg swings through at its usual speed, then stays out in front until it lands
    float offset  = bound_left ? 0.f : 0.5f;
    float p       = fract(phase + offset);
    swing_rate    = approach(swing_rate, glm::mix(1.f, jump_swing_rate(), running), 12.f * dt);
    if (p > 0.5f && p < STRIDE_HELD)
        phase = fract(std::min(p + swing_rate * std::max(std::abs(speed), 12.f) * dt / std::max(gait.cycle, 1.f), STRIDE_HELD) - offset);

    // Meeting the ground is what ends the fall; see update_gait. This is only for a leg stuck on something
    if (bound_age < bound_length() + 0.3f || !ground_ahead(bound_left)) return;
    bounding  = false;
    wait_time = 1.f;   // update_gait pins it where it is
}

// How fast the legs should swing for the front one to be out just as the body comes down
float RagdollController::jump_swing_rate() const
{
    if (running <= 0.3f || legs[0].planted || legs[1].planted) return 1.f;
    float g     = pe->world.gravity;
    float rise  = -(velocity().y - support_vel.y + speed * grade);
    float above = ground_y - position().y - (HIP_BELOW_COM * std::cos(lean) + THIGH_LEN + SHIN_LEN + ANKLE_HEIGHT - 1.f);
    float fall  = (rise + std::sqrt(std::max(rise * rise + 2.f * g * above, 0.f))) / g;
    float to_go = std::max(STRIDE_HELD - 0.5f - fract(2.f * phase) * 0.5f, 0.f) * gait.cycle / std::max(std::abs(speed), 12.f);
    return std::clamp(to_go / std::max(fall, 1.f / 60.f), 0.3f, 1.3f);
}

float RagdollController::take_off_speed() const
{
    float g    = pe->world.gravity;
    float jump = std::sqrt(2.f * g * std::max(gait.bob, 0.f));
    // Where the hill gets steeper, jump for the ground at the next step, not for the bit underfoot
    if (support && travel_dir == facing_dir) {
        float step = std::abs(speed) * 0.2f;   // about one step ahead
        if (auto next = ground_below({ position().x + travel_dir * step, position().y - 12.f }, 60.f)) {
            float climb = (ground_y - next->point.y) / std::max(step, 1.f);
            jump += 1.4f * std::abs(speed) * std::clamp(climb - grade * travel_dir, 0.f, 0.6f) * ramp(climb, 0.1f, 0.4f) * ramp(step, 5.f, 15.f);
        }
    }
    // Downhill the ground falls away, so the same jump would last much longer
    return jump * glm::mix(1.f, params.downhill_jump, bounce);
}

// Every running step is a small jump: up off the pushing foot, down onto the other, knees giving in between
glm::vec3 RagdollController::stride_curve() const
{
    float weight = running * (1.f - bounce) * (1.f - 0.6f * ramp(grade * travel_dir, 0.3f, 0.9f));   // no room to dip on a steep climb
    float flight = 0.5f - gait.duty;   // of the cycle, twice per cycle
    if (weight <= 0.f || flight < 0.05f) return {};

    float rate = std::max(std::abs(speed), 12.f) / std::max(gait.cycle, 1.f);   // cycles per second
    float air  = flight / rate;
    // No higher than there is time for, or it would have to be yanked back down
    float fall = std::min(8.f * gait.bob / (air * air), pe->world.gravity) * weight;
    float peak = 0.5f * fall * air;
    float p    = fract(2.f * phase) * 0.5f;
    if (p >= gait.duty) {
        float t = (p - gait.duty) / rate;
        return { 0.5f * fall * t * (air - t), peak - fall * t, -fall };
    }
    float w = 0.5f * TAU * rate / (gait.duty * stance);
    float a = 0.5f * TAU * p / gait.duty;
    return { -peak / w * std::sin(a), -peak * std::cos(a), peak * w * std::sin(a) };
}

// A parabola in the air, then half a sine while the foot is down. Both ends meet at the same speed
glm::vec3 RagdollController::bound_curve() const
{
    if (bounce <= 0.f) return {};
    float fall = std::min(params.bound_fall, pe->world.gravity) * bounce;
    float peak = 0.5f * fall * bound_length();   // speed away from the slope at push-off
    if (bounding) {
        float t = std::min(bound_age, bound_length());
        return { 0.5f * fall * t * (bound_length() - t), peak - fall * t, -fall };
    }
    float p = fract(phase + (bound_left ? 0.f : 0.5f));
    if (p >= gait.duty) return {};
    float w = 0.5f * TAU * std::max(std::abs(speed), 12.f) / std::max(gait.cycle * gait.duty * stance, 1.f);
    float a = 0.5f * TAU * p / gait.duty;
    return { -peak / w * std::sin(a), -peak * std::cos(a), peak * w * std::sin(a) };
}

void RagdollController::update_leg(bool left, float dt)
{
    Leg&  leg     = legs[left ? 0 : 1];
    Joint hip_j   = left ? Joint::HipL   : Joint::HipR;
    Joint ankle_j = left ? Joint::AnkleL : Joint::AnkleR;
    if (!pe->joint_valid(muscles[(size_t)hip_j].hinge) || !pe->joint_valid(muscles[(size_t)ankle_j].hinge)) return;

    glm::vec2 vel   = pe->get_velocity(body(Limb::Torso));
    glm::vec2 hip   = anchor(hip_j) + vel * dt;   // where it will be once this pose applies
    glm::vec2 ankle = anchor(ankle_j, true);

    if (!support) {
        if (leg.planted || air_time <= dt) leg.lift_off = ankle - hip;
        leg.planted = leg.stepping = false;
        leg.swing   = 0.f;
        // Ease out of whatever the leg was doing when the ground went away
        glm::vec2 pose = air_foot(left, hip);
        // Mid-run: front leg out, reaching down as the ground comes up; back leg trailing
        glm::vec2 stride = left == air_left ? glm::vec2(travel_dir * (2.f + 6.f * reach), glm::mix(12.f, 13.3f, smooth01(brace)))
                                            : glm::vec2(-travel_dir * 8.f, 9.5f);
        pose = glm::mix(pose, stride, smooth01(air_pose));
        glm::vec2 goal = hip + glm::mix(leg.lift_off, pose, ramp(air_time, 0.f, 0.22f));
        float     tilt = 0.f;
        if (auto hit = ground_below({ goal.x, hip.y }, THIGH_LEN + SHIN_LEN + ANKLE_HEIGHT)) {
            goal.y = std::min(goal.y, hit->point.y - ANKLE_HEIGHT);
            tilt   = std::atan2(hit->normal.x, -hit->normal.y);
        }
        leg.foothold = goal;
        pose_leg(left, goal, tilt, brace < 0.5f, dt);
        return;
    }

    auto begin_swing = [&] {
        leg.planted  = false;
        leg.swing    = 0.f;
        leg.lift_off = ankle - hip;
        // A hard landing throws the back leg up under the hip; swing from a pose it can unfold from
        if (bound_landed) leg.lift_off.y = std::max(leg.lift_off.y, 9.f);
    };
    auto plant_at = [&](float x) {
        auto hit = moving ? foothold_at(x, hip) : foothold_near(x, hip);
        leg.planted = hit.has_value();
        if (hit) leg.plant = attach(*hit);
    };

    // Pick what this foot should be doing, and where it is headed (relative to the hip) if it's in the air
    float land_dx, swing_left;   // swing_left: seconds until touchdown
    if (moving) {
        float p       = fract(phase + (left ? 0.f : 0.5f));
        float v       = std::max(std::abs(speed), 12.f);
        bool  stance  = p < gait.duty;
        land_dx       = travel_dir * land_distance();
        leg.stepping  = false;
        if (stance && !leg.planted) {
            // Running, only a foot that touches the ground is on it. One torn loose just pushes off early,
            // and so does a walking one that was about to lift off anyway
            if (running < 0.3f && p < 0.7f * gait.duty) {
                plant_at(ankle.x);
                leg.swing = 0.f;
            }
        } else if (!stance) {
            if (leg.planted || leg.swing <= 0.f) begin_swing();
            leg.swing = std::max((p - gait.duty) / (1.f - gait.duty), 1e-3f);
        }
        swing_left = (1.f - leg.swing) * (1.f - gait.duty) * gait.cycle / (v * std::max(swing_rate, 0.3f));
    } else {
        // Standing: keep a foot on each side, stepping one at a time when it's too far off
        const Leg& other = legs[left ? 1 : 0];
        float      side  = facing_dir * (left ? -1.f : 1.f);
        land_dx = position().x + side * params.stand_foot_gap - hip.x;
        // At the edge of a ledge the usual spot may be thin air
        if (auto spot = foothold_near(hip.x + land_dx, hip)) land_dx = spot->point.x - hip.x;
        glm::vec2 at {}, n {};
        if (leg.planted && !other.stepping && resolve(leg.plant, at, n) &&
            std::abs(at.x - (hip.x + land_dx)) > params.stand_tolerance) {
            begin_swing();
            leg.stepping = true;
        }
        if (!leg.planted) {
            leg.stepping = true;
            if (leg.swing <= 0.f) leg.lift_off = ankle - hip;
            leg.swing += dt / std::max(params.stand_step_time, 0.01f);
            // Down early, near enough to where it was going
            auto touch = !other.planted ? foot_touch(left, TOUCHING)
                       : leg.swing > 0.6f && std::abs(ankle.x - hip.x - land_dx) < 0.7f * params.stand_tolerance
                       ? foot_touch(left, TOUCHING) : std::nullopt;
            if (touch) {
                leg.plant   = *touch;
                leg.planted = true;
            } else if (leg.swing >= 1.f) {
                plant_at(hip.x + land_dx);
            }
            if (touch || leg.swing >= 1.f) {
                leg.swing    = 0.f;
                leg.stepping = false;
            }
        }
        swing_left = (1.f - leg.swing) * params.stand_step_time;
    }

    glm::vec2 point {}, normal { 0.f, -1.f };
    if (leg.planted) {
        bool ok = resolve(leg.plant, point, normal);
        // Ground gone, or dragged out of reach
        if (!ok || glm::distance(point, hip) > THIGH_LEN + SHIN_LEN + ANKLE_HEIGHT + 4.f) {
            begin_swing();
            if (moving && running >= 0.3f) phase = fract(gait.duty - 1e-3f - (left ? 0.f : 0.5f));
        }
    }
    // The leg is out of length: that was the push-off
    if (leg.planted && moving && (running >= 0.3f || grade * travel_dir > 0.4f) && (point.x - hip.x) * travel_dir < 0.f &&
        glm::distance(point + normal * ANKLE_HEIGHT, hip) > THIGH_LEN + SHIN_LEN + 0.3f) {
        begin_swing();
        phase = fract(gait.duty - 1e-3f - (left ? 0.f : 0.5f));
    }
    if (leg.planted) {
        leg.foothold = point;
        pose_leg(left, point + normal * ANKLE_HEIGHT, std::atan2(normal.x, -normal.y), false, dt);
        return;
    }

    // Swing: travel relative to the hip, over whatever lies between, landing where the hip will need it
    // Running, the leg is out in front before the ground gets there
    float s      = std::clamp(leg.swing / (moving ? glm::mix(0.92f, params.extend_by, running) : 1.f), 0.f, 1.f);
    float land_x = hip.x + land_dx + (speed + support_vel.x) * swing_left;
    float land_y = support->point.y;
    // Beyond leg's length the ray only guesses at the terrain, which is all that's needed until touchdown
    if (auto hit = foothold_at(land_x, hip)) {
        // The body rises with a slope as it gets there, so follow the slope back to where that puts the foot now
        land_y = hit->point.y - (hip.x + land_dx - hit->point.x) * hit->normal.x / hit->normal.y;
        normal = hit->normal;
    }
    leg.foothold = { land_x, land_y };

    float lift_y = hip.y + leg.lift_off.y;
    float down_y = land_y - ANKLE_HEIGHT;
    // Running, the leg doesn't chase the ground: it is held out ready, and the body brings it down
    if (moving)
        down_y = glm::mix(down_y, hip.y + std::min(hips - 0.5f, THIGH_LEN + SHIN_LEN) - land_dx * grade, running);
    // Straighten the knee as the leg comes out. Where the ground is closer than that, the foot stops at it below
    // Not running backwards: the body would vault over a straight leg instead of the knee giving in
    if (moving && travel_dir == facing_dir) {
        float full     = THIGH_LEN + SHIN_LEN - 0.1f;
        float straight = hip.y + std::sqrt(std::max(full * full - land_dx * land_dx, 0.f));
        down_y = glm::mix(down_y, std::max(down_y, straight), params.front_extend * running);
    }
    // The ground wasn't where it should have been: reach down for it
    float late = bounding ? (left == bound_left ? bound_age - bound_length() : 0.f)
                          : fract(phase + (left ? 0.f : 0.5f)) >= STRIDE_HELD - 1e-3f ? wait_time : 0.f;
    if (moving) down_y += 80.f * std::clamp(late, 0.f, 0.1f);
    // It is also closer further back, most of all on a hill going down
    float reach_x = land_dx * (1.f - ramp(late, 0.f, 0.15f) * glm::mix(0.4f, 0.6f, ramp(-grade * travel_dir, 0.1f, 0.5f)));
    float climb  = lift_y - down_y;                       // > 0 when stepping up
    float level  = climb > 0.f ? smooth01(s * 2.f) : smooth01(s * 2.f - 1.f);
    float lift   = (moving ? gait.foot_lift : 1.5f) * std::sin(PI * std::pow(s, glm::mix(0.85f, params.follow_through, ramp(std::abs(speed), params.walk.speed, params.run.speed))));
    // The hips are already low while the knees take a landing
    lift *= 1.f - 0.7f * std::min(crouch / std::max(params.land_crouch_max, 0.1f), 1.f);
    glm::vec2 goal { hip.x + glm::mix(leg.lift_off.x, reach_x, smooth01(s)),
                     glm::mix(lift_y, down_y, level) - lift };
    // Clear the ground being passed over, not just the two ends
    // On a steep climb the hill in front of the hips is higher than they are, so look from further up
    float above = moving && grade * travel_dir > 0.4f ? 8.f : 0.f;
    if (auto under = ground_below({ goal.x, hip.y - above }, THIGH_LEN + SHIN_LEN + ANKLE_HEIGHT + above)) {
        float clear = (1.5f + 2.f * std::clamp(grade * travel_dir, 0.f, 1.f)) * std::sin(PI * s);
        // A straightened leg would reach the ground early and cut the stride short: stay just off it until it's time
        if (moving)
            clear = std::max(clear, (1.8f + 3.f * std::clamp(grade * travel_dir, 0.f, 1.f)) * running * params.front_extend * ramp(s, 0.5f, 0.8f) *
                                    (1.f - ramp(fract(phase + (left ? 0.f : 0.5f)), 0.9f, 0.96f)));
        goal.y = std::min(goal.y, under->point.y - ANKLE_HEIGHT - clear);
    }
    // Running backwards the body would vault over a straight leg, so always land with some bend left in the knee
    if (moving && travel_dir != facing_dir) {
        float longest = THIGH_LEN + SHIN_LEN - 2.f * running;
        float length  = glm::distance(goal, hip);
        if (length > longest) goal = hip + (goal - hip) * (longest / length);
    }
    // Any closer to the hip and the leg can't fold enough: it would flip around behind the body instead
    goal.y = std::max(goal.y, hip.y + MIN_TUCK);

    // Fold the back leg up behind after it has pushed off, and unfold it as it comes through
    if (moving) {
        float p    = fract(phase + (left ? 0.f : 0.5f));
        float bend = glm::mix(params.back_bend, params.back_bend_down, bounce) *
                     ramp(std::abs(speed), params.walk.speed, 0.6f * params.run.speed) *
                     (travel_dir == facing_dir ? ramp(p, gait.duty + params.back_hold, 0.5f) : ramp(p, gait.duty, 0.36f)) * (1.f - ramp(p, 0.55f, 0.5f + gait.duty));
        if (bend > 0.f) {
            // Knees only bend one way: running backwards, the trailing leg is lifted knee first instead
            bool      ahead  = travel_dir == facing_dir;
            // On a steep hill there's no room for the knee, so the heel comes up instead
            float     steep  = ramp(std::abs(grade), 0.1f, 0.4f);
            // Going down one, the knee is carried further forward, or it would hit the hill on landing
            float     tuck   = glm::mix(0.15f, -0.6f, ramp(-grade * travel_dir, 0.4f, 0.9f));
            float     thigh  = ahead ? travel_dir * tuck : -facing_dir * glm::mix(1.1f, 0.4f, steep);
            float     shin   = ahead ? thigh + travel_dir * 2.2f : facing_dir * glm::mix(1.2f, 1.6f, steep);
            glm::vec2 folded = hip + limb_dir(thigh) * THIGH_LEN + limb_dir(shin) * SHIN_LEN;
            goal = glm::mix(goal, folded, bend);
        }
    }
    // Uphill the foot is kept in line with the hill all the way, or the toes catch on it
    pose_leg(left, goal, std::atan2(normal.x, -normal.y), s < 0.75f * (1.f - ramp(grade * travel_dir, 0.1f, 0.3f)), dt);
}

// A leg caught on the terrain (a shin behind the crest of a hill, say) can't always pull itself out.
// If it stays far from its pose, let it pass through things until it has caught up
void RagdollController::free_jammed_leg(bool left, float dt)
{
    Leg&  leg   = legs[left ? 0 : 1];
    float error = 0.f;
    for (Joint j : { left ? Joint::HipL : Joint::HipR, left ? Joint::KneeL : Joint::KneeR,
                     left ? Joint::AnkleL : Joint::AnkleR }) {
        const Muscle& m = muscles[(size_t)j];
        if (!pe->joint_valid(m.hinge) || !limb_ok(m.parent) || !limb_ok(m.child)) return;
        error = std::max(error, std::abs(wrap_angle(angle_of(m.parent) - angle_of(m.child) - m.target)));
    }
    // Backing down a steep hill, the trailing leg can wedge against it and lever the body off. Let go early
    bool wedge = moving && !leg.planted && travel_dir != facing_dir && grade * travel_dir < -0.5f;
    leg.jam = !support ? 0.f : std::max(leg.jam + (error > (wedge ? 0.45f : 0.7f) ? dt : -dt), 0.f);

    bool ghost = leg.ghost ? error > 0.35f && support : leg.jam > (wedge ? 0.04f : 0.12f);
    leg.ghost  = ghost;
    // Running up a steep hill there is no room for the knees: they would hit it every step and stop the body.
    // Nor for a foot on its way up from behind. Coming down in front it does collide, or it would sink in
    bool climb  = moving && running > 0.1f && grade * travel_dir > 0.4f;
    bool behind = !leg.planted && fract(phase + (left ? 0.f : 0.5f)) < 0.5f;
    for (Limb l : { left ? Limb::ThighL : Limb::ThighR, left ? Limb::LowerLegL : Limb::LowerLegR,
                    left ? Limb::FootL : Limb::FootR })
        if (limb_ok(l)) {
            bool foot = l == Limb::FootL || l == Limb::FootR;
            pe->world.bodies[body(l)].collision_mask = ghost || (climb && (!foot || behind)) ? 0u : PLAYER_MASK;
        }
}

bool RagdollController::leg_pushing(bool left) const
{
    return legs[left ? 0 : 1].planted && pe->joint_valid(legs[left ? 0 : 1].pin);
}

// Hinge planted feet to whatever they stand on, and let go of the others
void RagdollController::sync_pins()
{
    for (bool left : { true, false }) {
        Leg& leg = legs[left ? 0 : 1];
        bool held = pe->joint_valid(leg.pin);
        bool want = support && leg.planted;
        if (held && (!want || pe->joint_def(leg.pin).body_a != leg.plant.body)) {
            pe->remove_joint(leg.pin);
            leg.pin = {};
            held    = false;
        }
        if (!want || held) continue;

        glm::vec2 point {}, normal {};
        if (!resolve(leg.plant, point, normal)) continue;
        // Hold the foot where it is; a big gap means it isn't there yet
        Limb      foot  = left ? Limb::FootL : Limb::FootR;
        glm::vec2 ankle = anchor(left ? Joint::AnkleL : Joint::AnkleR, true);
        if (glm::distance(ankle, point + normal * ANKLE_HEIGHT) > 2.5f) continue;
        JointDef def;
        def.type     = JointType::Revolute;
        def.body_a   = leg.plant.body;
        def.body_b   = body(foot);
        def.anchor_a = leg.plant.local;
        def.anchor_b = glm::rotate(point - pe->get_position(body(foot)), -angle_of(foot));
        // The foot lies flat on the ground, or gets there, but doesn't tip through it
        float ground = pe->get_rotation(leg.plant.body);
        float flat   = wrap_angle(ground - std::atan2(normal.x, -normal.y));
        float off    = wrap_angle(ground - angle_of(foot) - flat);
        def.enable_limit = true;
        def.limit_center = flat;
        def.limit_min    = std::min(off, 0.f) - 0.05f;
        def.limit_max    = std::max(off, 0.f) + 0.05f;
        leg.pin      = pe->add_joint(def);
    }
}

// Turn the wanted push on the body into hip and knee torques of the legs that stand on something
void RagdollController::push_with_legs()
{
    float share[2] {}, total = 0.f;
    for (int i = 0; i < 2; i++) {
        if (!leg_pushing(i == 0)) continue;
        glm::vec2 point {}, normal {};
        resolve(legs[i].plant, point, normal);
        // The leg closer to being under the hip takes more of the load
        share[i] = 1.f / (2.f + std::abs(point.x - anchor(i == 0 ? Joint::HipL : Joint::HipR).x));
        total   += share[i];
    }
    if (total <= 0.f || !support) return;

    for (int i = 0; i < 2; i++) {
        if (share[i] <= 0.f) continue;
        Joint     hip_j = i == 0 ? Joint::HipL : Joint::HipR, knee_j = i == 0 ? Joint::KneeL : Joint::KneeR;
        glm::vec2 foot {}, normal {};
        resolve(legs[i].plant, foot, normal);
        glm::vec2 push = leg_push * (share[i] / total);
        auto turning = [&](glm::vec2 from) { glm::vec2 r = foot - from; return r.x * push.y - r.y * push.x; };
        // Torque on the thigh and on the shin that makes the ground push back with exactly that force
        for (auto [j, torque] : { std::pair { hip_j, -turning(anchor(hip_j)) }, std::pair { knee_j, -turning(anchor(knee_j)) } }) {
            Muscle& m = muscles[(size_t)j];
            if (!pe->joint_valid(m.spring)) continue;
            // A spring wound up by a fixed angle, as stiff as it takes to give that torque
            constexpr float WIND = 1.2f;
            float inertia = std::max(pe->joint_angular_mass(m.spring), 1e-3f);
            float hz      = std::sqrt(std::abs(torque) / WIND / inertia) / TAU;
            float now     = angle_of(m.parent) - angle_of(m.child);
            // Never quite zero: a motor joint with no strength at all keeps repeating its last torque
            pe->set_joint_spring(m.spring, std::max(hz, 1.f), 0.05f, std::max(2.f * std::abs(torque), 1.f));
            pe->set_joint_target_angle(m.spring, wrap_angle(now - (torque > 0.f ? WIND : -WIND)));
        }
    }
}

void RagdollController::pose_leg(bool left, glm::vec2 ankle_target, float foot_angle, bool foot_follows_shin, float dt)
{
    Joint hip   = left ? Joint::HipL   : Joint::HipR;
    Joint knee  = left ? Joint::KneeL  : Joint::KneeR;
    Joint ankle = left ? Joint::AnkleL : Joint::AnkleR;

    glm::vec2 hip_pos = anchor(hip) + pe->get_velocity(body(Limb::Torso)) * dt;
    auto [thigh, shin] = two_bone_ik(hip_pos, ankle_target, THIGH_LEN, SHIN_LEN, -facing_dir);
    if (foot_follows_shin) {
        // Toes trail behind the shin, but not into a hill rising behind the foot
        // (or, going down backwards, in front of it)
        float hill = std::clamp(travel_dir == facing_dir ? -slope * facing_dir : std::abs(slope), 0.f, 1.f);
        // Climbing, they lift clear of the hill in front as the foot comes through
        if (travel_dir == facing_dir && slope * facing_dir > 0.f)
            hill = std::min(2.f * slope * facing_dir, 1.f) * ramp((ankle_target.x - hip_pos.x) * facing_dir, -6.f, 0.f);
        foot_angle = glm::mix(0.7f * wrap_angle(shin) + 0.2f * facing_dir, foot_angle, 0.8f * hill);
    }

    set_muscle(hip,   angle_of(Limb::Torso), thigh, dt);
    set_muscle(knee,  thigh, shin, dt);
    set_muscle(ankle, shin, foot_angle, dt);

    uint32_t color = left ? 0x00FF00FF : 0xFF0000FF;
    DebugDraw::get().point(legs[left ? 0 : 1].foothold, 1.5f, color);
}

// Where a foot hangs in the air, relative to its hip
glm::vec2 RagdollController::air_foot(bool left, glm::vec2 hip) const
{
    // Split stance that slowly pedals; the leg that was in front stays in front
    const Leg& leg   = legs[left ? 0 : 1];
    const Leg& other = legs[left ? 1 : 0];
    float dir   = std::abs(speed) > 10.f ? travel_dir : facing_dir;
    float lead  = (leg.lift_off.x - other.lift_off.x) * dir > 0.f || (leg.lift_off.x == other.lift_off.x && left)
                ? 1.f : -1.f;
    float a     = air_time * 7.f + (lead > 0.f ? 0.f : PI);
    float r     = 1.f + 1.5f * ramp(fall_speed, 30.f, 200.f);
    glm::vec2 loose { dir * (lead > 0.f ? 5.f : -4.5f) + dir * r * std::cos(a),
                      (lead > 0.f ? 10.5f : 12.5f) + r * std::sin(a) };

    // Bracing: legs nearly straight, feet apart and ahead of the body so it lands over them
    glm::vec2 ready { dir * lead * 3.f + std::clamp(speed * 0.04f, -5.f, 5.f), 14.8f };
    return glm::mix(loose, ready, smooth01(brace));
}

// ── Arms ──────────────────────────────────────────────────────────────────────

void RagdollController::update_arms(float dt)
{
    float torso = angle_of(Limb::Torso);
    if (limb_ok(Limb::Head)) set_muscle(Joint::Neck, torso, 0.3f * lean, dt);

    // Pointing arm: straight at the cursor
    glm::vec2 shoulder_r = anchor(Joint::ShoulderR);
    glm::vec2 to_aim     = aim_pos - shoulder_r;
    float     aim        = glm::length(to_aim) > 1.f ? angle_toward(to_aim) : -facing_dir * 0.5f * PI;
    set_muscle(Joint::ShoulderR, torso, aim, dt);
    set_muscle(Joint::ElbowR,    aim,   aim, dt);
    set_muscle(Joint::WristR,    aim,   aim, dt);

    // Free arm, slow: hand on the other elbow
    glm::vec2 shoulder_l = anchor(Joint::ShoulderL);
    glm::vec2 grip       = shoulder_r + limb_dir(aim) * (UPPER_ARM_LEN + params.hold_offset);
    auto [hold_upper, hold_fore] =
        two_bone_ik(shoulder_l, grip, UPPER_ARM_LEN, FOREARM_LEN + HAND_REACH, facing_dir);

    // Free arm, fast: pump against the leg on the same side
    float swing      = std::cos(TAU * phase) * travel_dir * facing_dir;   // 1 when the left foot is furthest ahead
    float reach      = swing < 0.f ? -swing * params.pump_forward : -swing * params.pump_back;
    float pump_upper = torso - facing_dir * reach;
    float pump_fore  = pump_upper - facing_dir * (params.pump_elbow + 0.25f * -swing);

    float pump  = ramp(std::abs(speed), params.hold_max_speed, params.pump_min_speed);
    float upper = mix_angle(hold_upper, pump_upper, pump);
    float bend  = glm::mix(wrap_angle(hold_upper - hold_fore), wrap_angle(pump_upper - pump_fore), pump);

    // Falling: thrown up behind for balance, flailing more the faster the drop
    float air = ramp(air_time, 0.05f, 0.3f);
    if (air > 0.f) {
        float flail = std::sin(air_time * 11.f) * (0.2f + 0.6f * ramp(fall_speed, 40.f, 250.f));
        upper = mix_angle(upper, torso + facing_dir * (1.7f + flail), air);
        bend  = glm::mix(bend, facing_dir * (0.6f + 0.4f * flail), air);
    }
    set_muscle(Joint::ShoulderL, torso, upper, dt);
    set_muscle(Joint::ElbowL,    upper, upper - bend, dt);
    set_muscle(Joint::WristL,    0.f,   0.f, dt);
}

// ── Update ────────────────────────────────────────────────────────────────────

void RagdollController::apply_inputs(float move_dir, bool walk, glm::vec2 aim)
{
    move_input = std::clamp(move_dir, -1.f, 1.f);
    walk_input = walk;
    aim_pos    = aim;
}

void RagdollController::track_air(float dt)
{
    glm::vec2 vel = velocity();
    brace = 0.f;
    if (support) {
        // Knees give on landing, then straighten
        if (air_time > 0.05f) crouch = std::min(fall_speed * params.land_crouch, params.land_crouch_max);
        else                  crouch = approach(crouch, 0.f, params.land_recover * dt);
        air_time   = 0.f;
        fall_speed = 0.f;
        slope     += 0.3f * (std::clamp(support->normal.x / support->normal.y, -2.f, 2.f) - slope);
        return;
    }
    air_time  += dt;
    fall_speed = std::max(vel.y, 0.f);
    slope     *= 0.9f;

    if (fall_speed > 10.f && params.brace_time > 0.f) {
        // Look along the path of the fall, from the soles
        glm::vec2 feet = position() + glm::vec2(0.f, HIP_BELOW_COM + params.stand_hip_height - 4.f);
        float     len  = glm::length(vel) * params.brace_time + 4.f;
        if (auto hit = pe->raycast(feet, glm::normalize(vel), len, PLAYER_MASK))
            if (-hit->normal.y >= std::cos(params.max_slope)) brace = 1.f - hit->distance / len;
        brace = std::min(1.f, 2.f * brace);
    }
}

void RagdollController::update(float dt, bool apply_controls)
{
    ZoneScoped;
    if (dt <= 0.f || !is_valid()) return;
    if (!apply_controls) move_input = 0.f;

    if (apply_controls) {
        float dx = aim_pos.x - position().x;
        if (std::abs(dx) > params.turn_deadzone) turn(dx > 0.f ? 1.f : -1.f);
    }

    tune_muscles();
    find_support();
    track_air(dt);
    drive_body(dt, apply_controls);
    update_gait(dt);
    free_jammed_leg(true,  dt);
    free_jammed_leg(false, dt);
    update_leg(true,  dt);
    update_leg(false, dt);
    sync_pins();
    push_with_legs();
    update_arms(dt);
}

void RagdollController::draw_ui()
{
    ImGui::Text("%s  speed %.0f  phase %.2f", !support ? "airborne" : bounding ? "bounding" : moving ? "moving" : "standing", speed, phase);
    ImGui::Text("feet: L %s  R %s", legs[0].planted ? "down" : "up", legs[1].planted ? "down" : "up");
    ImGui::TextDisabled("A/D run, hold shift to walk");

    auto gait_ui = [](const char* name, Gait& g, const char* bob, float bob_max) {
        if (!ImGui::TreeNode(name)) return;
        ImGui::SliderFloat("Speed",      &g.speed,      10.f, 250.f);
        ImGui::SliderFloat("Cycle",      &g.cycle,      10.f, 200.f);
        ImGui::SliderFloat("Duty",       &g.duty,       0.15f, 0.8f);
        ImGui::SliderFloat("Hip height", &g.hip_height, 8.f,  16.f);
        ImGui::SliderFloat("Foot lift",  &g.foot_lift,  0.f,  12.f);
        ImGui::SliderFloat(bob,          &g.bob,        0.f,  bob_max);
        ImGui::SliderFloat("Lean",       &g.lean,       0.f,  0.8f);
        ImGui::TreePop();
    };
    gait_ui("Walk", params.walk, "Bob", 8.f);
    gait_ui("Run",  params.run, "Jump height", 25.f);
    if (ImGui::TreeNode("Movement")) {
        ImGui::SliderFloat("Leg push",          &params.leg_accel,         200.f, 4000.f);
        ImGui::SliderFloat("Downhill jump",     &params.downhill_jump,     0.f, 1.5f);
        ImGui::SliderFloat("Push up when low",  &params.push_height,       0.f, 12.f);
        ImGui::SliderFloat("Foot grip",         &params.foot_grip,         0.2f, 3.f);
        ImGui::SliderFloat("Front leg reach",   &params.front_reach,       0.f, 1.2f);
        ImGui::SliderFloat("Front leg out by",  &params.extend_by,         0.5f, 1.f);
        ImGui::SliderFloat("Front leg straightness", &params.front_extend, 0.f, 1.f);
        ImGui::SliderFloat("Back leg hold",     &params.back_hold,         0.f, 0.25f);
        ImGui::SliderFloat("Back leg bend",     &params.back_bend,         0.f, 1.f);
        ImGui::SliderFloat("Back leg bend, downhill", &params.back_bend_down, 0.f, 1.f);
        ImGui::SliderFloat("Follow through",    &params.follow_through,    0.5f, 2.5f);
        ImGui::SliderFloat("Backward scale", &params.backward_scale, 0.2f, 1.f);
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Balance")) {
        ImGui::SliderFloat("Stand hip height",  &params.stand_hip_height,  8.f, 16.f);
        ImGui::SliderFloat("Ride hertz",        &params.ride_hertz,        0.5f, 8.f);
        ImGui::SliderFloat("Ride damping",      &params.ride_damping,      0.f, 1.2f);
        ImGui::SliderFloat("Upright hertz",     &params.upright_hertz,     0.f, 20.f);
        ImGui::SliderFloat("Upright max accel", &params.upright_max_accel, 0.f, 3000.f);
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Slopes and falling")) {
        ImGui::SliderFloat("Bound air time",    &params.bound_time,        0.f, 0.6f);
        ImGui::SliderFloat("Bound fall",        &params.bound_fall,        0.f, 300.f);
        ImGui::SliderFloat("Bound min slope",   &params.bound_min_slope,   0.f, 1.f);
        ImGui::SliderFloat("Uphill slowdown",   &params.uphill_slowdown,   0.f, 1.f);
        ImGui::SliderFloat("Downhill slowdown", &params.downhill_slowdown, 0.f, 1.f);
        ImGui::SliderFloat("Slope lean",        &params.slope_lean,        0.f, 1.f);
        ImGui::SliderFloat("Slope crouch",      &params.slope_crouch,      0.f, 10.f);
        ImGui::SliderFloat("Step down depth",   &params.ride_grip,         0.f, 20.f);
        ImGui::SliderFloat("Brace time",        &params.brace_time,        0.f, 0.6f);
        ImGui::SliderFloat("Landing crouch",    &params.land_crouch,       0.f, 0.06f);
        ImGui::SliderFloat("Landing recovery",  &params.land_recover,      1.f, 60.f);
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Muscles")) {
        ImGui::SliderFloat("Leg hertz",     &params.leg_hertz,      0.f, 25.f);
        ImGui::SliderFloat("Leg max accel", &params.leg_max_accel,  0.f, 8000.f);
        ImGui::SliderFloat("Arm hertz",     &params.arm_hertz,      0.f, 25.f);
        ImGui::SliderFloat("Arm max accel", &params.arm_max_accel,  0.f, 8000.f);
        ImGui::SliderFloat("Damping",       &params.muscle_damping, 0.1f, 2.f);
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Free arm")) {
        ImGui::SliderFloat("Pump forward",     &params.pump_forward,   0.f, 2.f);
        ImGui::SliderFloat("Pump back",        &params.pump_back,      0.f, 2.f);
        ImGui::SliderFloat("Pump elbow",       &params.pump_elbow,     0.f, 2.5f);
        ImGui::SliderFloat("Let go above",     &params.hold_max_speed, 0.f, 200.f);
        ImGui::SliderFloat("Full pump above",  &params.pump_min_speed, 0.f, 200.f);
        ImGui::TreePop();
    }
}
