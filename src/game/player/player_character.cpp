#include "player_character.h"
#include <src/renderer/residua_engine.h>
#include <src/game/debug_draw.h>
#include <imgui.h>
#include <glm/gtx/rotate_vector.hpp>
#include <limits>
#include <cmath>
#include <algorithm>
#include <fmt/core.h>
#include <iostream>
#include <tracy/Tracy.hpp>

static const std::unordered_map<std::string, Limb> LIMB_FROM_ID = {
    { "torso",       Limb::Torso      },
    { "head",        Limb::Head       },
    { "upper_arm_l", Limb::UpperArmL  },
    { "forearm_l",   Limb::ForearmL   },
    { "hand_l",      Limb::HandL      },
    { "upper_arm_r", Limb::UpperArmR  },
    { "forearm_r",   Limb::ForearmR   },
    { "hand_r",      Limb::HandR      },
    { "thigh_l",     Limb::ThighL     },
    { "lower_leg_l", Limb::LowerLegL  },
    { "foot_l",      Limb::FootL      },
    { "thigh_r",     Limb::ThighR     },
    { "lower_leg_r", Limb::LowerLegR  },
    { "foot_r",      Limb::FootR      },
};

static const std::unordered_map<std::string, Joint> JOINT_FROM_ID = {
    { "neck",       Joint::Neck      },
    { "shoulder_l", Joint::ShoulderL },
    { "elbow_l",    Joint::ElbowL    },
    { "wrist_l",    Joint::WristL    },
    { "shoulder_r", Joint::ShoulderR },
    { "elbow_r",    Joint::ElbowR    },
    { "wrist_r",    Joint::WristR    },
    { "hip_l",      Joint::HipL      },
    { "knee_l",     Joint::KneeL     },
    { "ankle_l",    Joint::AnkleL    },
    { "hip_r",      Joint::HipR      },
    { "knee_r",     Joint::KneeR     },
    { "ankle_r",    Joint::AnkleR    },
};

// ── Limb skeleton ---------------------------------────────────────────────────
static constexpr float THIGH_LEN        =  8.f;
static constexpr float LOWER_LEN        =  8.f;
static constexpr float HIP_X            =  2.0f;
static constexpr float HIP_Y            =  8.f;
static constexpr float ANKLE_RAISE      =  1.f;

// ── Arm skeleton ──────────────────────────────────────────────────────────────
static constexpr float SHOULDER_X       =  3.f;
static constexpr float SHOULDER_Y       = -6.f;
static constexpr float UPPER_ARM_LEN    =  9.f;
static constexpr float UPPER_ARM_MID    =  4.5f;
static constexpr float FOREARM_LEN      =  5.f;

// ── Step detection ────────────────────────────────────────────────────────────
static constexpr float STEP_RAY_DIST      =  80.f;

static constexpr float FULL_JUMP_POWER = 0.4f;   // full-power jump impulse scale (jump_impulse * this)
static constexpr float JUMP_DELAY = 0.2f;
static constexpr glm::vec2 JUMP_RATIO = {1.0f, 1.0f};
static constexpr float JUMP_ANIMATION_LENGTH = 0.3f;
static constexpr float LANDING_ANIMATION_LENGTH = 0.15f;
static constexpr float AIRBORNE_DELAY = 0.1f;

static float wrap_angle(float a)
{
    return std::atan2(std::sin(a), std::cos(a));
}

void PlayerCharacter::load_assets(const char* config_path)
{
    if (!char_config.load(config_path)) {
        fmt::print("[PlayerCharacter] Failed to load character config: {}\n", config_path);
        return;
    }
    limb_images.clear();
    for (const auto& [id, sprite] : char_config.limb_sprites)
        limb_images[id] = load_body_image(("../" + sprite).c_str());

    // Build animatable-joint mask and angle limits from character config
    joint_animatable.fill(false);
    joint_limited.fill(false);
    joint_angle_min.fill(-3.14159f);
    joint_angle_max.fill( 3.14159f);
    for (const auto& [jid, jc] : char_config.joints) {
        auto it = JOINT_FROM_ID.find(jid);
        if (it != JOINT_FROM_ID.end()) {
            size_t idx = (size_t)it->second;
            joint_animatable[idx] = jc.animatable;
            joint_angle_min [idx] = jc.angle_min;
            joint_angle_max [idx] = jc.angle_max;
            joint_limited   [idx] = (jc.angle_max - jc.angle_min) < 6.2831f;
        }
    }
}

uint32_t PlayerCharacter::spawn_limb(ResiduaEngine& re,
                                      const LoadedBodyImage& img, glm::vec2 world_pos,
                                      float density)
{
    RigidBody rb;
    rb.sprite = img;
    rb.compute_mass_properties(density > 0.f ? density : 1.f);
    rb.generate_shape();
    rb.position        = glm::vec3(world_pos, 0.f);
    rb.collision_layer = PLAYER_LAYER;
    rb.collision_mask  = PLAYER_MASK;
    return pe->add_body(&re, std::move(rb));
}

void PlayerCharacter::add_joint(Joint jnt, Limb parent, Limb child,
                                 glm::vec2 rA_local, glm::vec2 rB_local,
                                 float /*bend_stiffness*/, float /*max_torque*/)
{
    JointDef def;
    def.type          = JointType::Revolute;
    def.body_a        = limbs[(size_t)parent];
    def.body_b        = limbs[(size_t)child];
    def.anchor_a      = rA_local;
    def.anchor_b      = rB_local;
    def.hertz         = joint_bend_hz;
    def.damping_ratio = joint_bend_damping_ratio;
    bool left_arm  = (jnt == Joint::ShoulderL || jnt == Joint::ElbowL || jnt == Joint::WristL);
    bool right_arm = (jnt == Joint::ShoulderR || jnt == Joint::ElbowR || jnt == Joint::WristR);
    if (left_arm)
        def.angular_reaction = false;
    // servo arms - set as very light
    def.servo = left_arm || right_arm;
    joint_ids[(size_t)jnt] = pe->add_joint(def);
}

void PlayerCharacter::set_rest_angle(Joint jnt, float parent_angle, float child_angle)
{
    joint_goal_angle[(size_t)jnt] = parent_angle - child_angle;
}

void PlayerCharacter::spawn(PhysicsEngine& physics, ResiduaEngine& re, glm::vec2 pos)
{
    pe = &physics;
    limbs.fill(INVALID);
    joint_ids.fill({});
    facing_dir     = 1.f;   
    arm_elbow_side = 1.f;

    auto offsets = char_config.compute_spawn_offsets();

    // Spawn all limbs from JSON definition
    for (const auto& [lid, sprite] : char_config.limb_sprites) {
        auto lit = LIMB_FROM_ID.find(lid);
        if (lit == LIMB_FROM_ID.end()) continue;
        glm::vec2 spawn_pos = pos + offsets.at(lid);

        auto density_it = char_config.limb_densities.find(lid);
        float density = (density_it != char_config.limb_densities.end()) ? density_it->second : 0.f;

        if (lid == "torso") {
            RigidBody rb;
            rb.sprite          = limb_images.at(lid);
            if (density > 0.f)
                rb.compute_mass_properties(density);
            else
                rb.compute_mass_properties();
            rb.generate_shape();
            rb.position        = glm::vec3(spawn_pos, 0.f);
            rb.collision_layer = PLAYER_LAYER;
            rb.collision_mask  = PLAYER_MASK;

            limbs[(size_t)lit->second] = pe->add_body(&re, std::move(rb));
        } else {
            limbs[(size_t)lit->second] = spawn_limb(re, limb_images.at(lid), spawn_pos, density);
        }
    }

    // Cache each foot's dynamic mass/inertia so sync_foot_pin() can zero them out
    // (static, pinned) and restore them (dynamic, swinging) later.
    {
        const RigidBody& fl = pe->world.bodies[limbs[(size_t)Limb::FootL]];
        foot_dyn_mass_l    = fl.mass;
        foot_dyn_inertia_l = fl.inertia;
        foot_friction_l    = fl.friction;
        const RigidBody& fr = pe->world.bodies[limbs[(size_t)Limb::FootR]];
        foot_dyn_mass_r    = fr.mass;
        foot_dyn_inertia_r = fr.inertia;
        foot_friction_r    = fr.friction;
    }

    for (const auto& [jid, jc] : char_config.joints) {
        auto jit  = JOINT_FROM_ID.find(jid);
        auto plit = LIMB_FROM_ID.find(jc.parent_limb);
        auto clit = LIMB_FROM_ID.find(jc.child_limb);
        if (jit == JOINT_FROM_ID.end() || plit == LIMB_FROM_ID.end() || clit == LIMB_FROM_ID.end())
            continue;
        add_joint(jit->second, plit->second, clit->second,
                  jc.attach_parent, jc.attach_child, -1.f, jc.max_torque);
    }

    joint_goal_angle.fill(0.f);
    for (const auto& [jid, jc] : char_config.joints) {
        auto jit = JOINT_FROM_ID.find(jid);
        if (jit != JOINT_FROM_ID.end())
            joint_goal_angle[(size_t)jit->second] = jc.default_angle;
    }

    // upright anchored torso
    {
        JointDef def;
        def.type   = JointType::AngleSpring;
        def.body_a = limbs[(size_t)Limb::Torso];
        torso_anchor = pe->add_joint(def);
    }
    left_step_target  = pos + offsets.at("foot_l");
    right_step_target = pos + offsets.at("foot_r");
    begin_standing();

    // Assign draw layers from JSON draw_order:
    //   items before "torso" → layer 1, "torso"/"head" → layer 2, after "head" → layer 3
    // TODO: integrate with larger draw order system. not exactly sure how this will work
    int layer = 1;
    for (const auto& lid : char_config.draw_order) {
        if (lid == "torso") layer = 2;
        auto lit = LIMB_FROM_ID.find(lid);
        if (lit != LIMB_FROM_ID.end()) {
            uint32_t bid = limbs[(size_t)lit->second];
            if (bid != INVALID)
                pe->world.bodies[bid].draw_layer = layer;
        }
        if (lid == "head") layer = 3;
    }
}

void PlayerCharacter::despawn()
{
    if (!is_valid()) return;

    release_anchor(true);
    release_anchor(false);

    for (JointId j : joint_ids)
        pe->remove_joint(j);
    joint_ids.fill({});

    pe->remove_joint(torso_anchor);
    torso_anchor = {};

    for (uint32_t id : limbs)
        if (id != INVALID) pe->remove_body(id);
    limbs.fill(INVALID);
}

// anchoring sets an anchor goal but the actual pinning is managed by sync_foot_pin
void PlayerCharacter::anchor_foot(bool left)
{
    uint32_t foot = foot_id(left);
    if (foot == INVALID || anim_state == AnimationState::Jumping) return;

    (left ? foot_anchored_l : foot_anchored_r) = true;

    sync_foot_pin(left);
}

void PlayerCharacter::release_anchor(bool left)
{
    (left ? foot_anchored_l : foot_anchored_r) = false;
    sync_foot_pin(left);
}

// when a foot should be anchored, this will attempt to place the foot in its anchored position and pin it there.
// behavior changes on non static ground
void PlayerCharacter::sync_foot_pin(bool left)
{
    uint32_t foot = foot_id(left);
    if (foot == INVALID) return;

    bool&           anchored = left ? foot_anchored_l : foot_anchored_r;
    bool&           pinned   = left ? foot_pinned_l   : foot_pinned_r;
    JointId&        pin      = foot_pin_joint(left);
    RigidBody&      rb       = pe->world.bodies[foot];

    // The ground body was removed out from under the joint
    if (pin && !foot_pin_alive(left)) {
        pin    = {};
        pinned = false;
    }

    auto unpin = [&] {
        pinned = false;
        if (pin) {
            pe->remove_joint(pin);
            pin = {};
            return;
        }
        rb.mass        = left ? foot_dyn_mass_l    : foot_dyn_mass_r;
        rb.inertia     = left ? foot_dyn_inertia_l : foot_dyn_inertia_r;
        rb.inv_mass    = rb.mass    > 0.f ? 1.f / rb.mass    : 0.f;
        rb.inv_inertia = rb.inertia > 0.f ? 1.f / rb.inertia : 0.f;
    };

    // Break under a strong enough impact
    if (pinned) {
        JointId ankle = joint_ids[(size_t)(left ? Joint::AnkleL : Joint::AnkleR)];
        if (pe->joint_valid(ankle)) {
            float force = glm::length(pe->get_joint_force(ankle));
            if (force > foot_pin_break_force) {
                unpin();
                anchored = false;
                return;
            }
        }
        // A foot can only push on a moving surface, never pull on it or out-grip friction
        if (pin && dynamic_pin_should_release(left)) {
            unpin();
            anchored = false;
            return;
        }
    }

    if (!anchored) {
        if (pinned) unpin();
        return;
    }

    if (pinned) return;

    RaycastHit hit {};
    if (!sole_clearance(left, foot_pin_snap_dist, &hit)) return;
    if (pe->world.bodies[hit.body_id].inv_mass > 0.f) {
        pin_to_dynamic(left, hit);
        return;
    }

    if (!snap_foot_to_ground(left)) return;

    // set to static body
    pinned         = true;
    rb.mass        = 0.f;
    rb.inv_mass    = 0.f;
    rb.inertia     = 0.f;
    rb.inv_inertia = 0.f;
    rb.velocity    = glm::vec3(0.f);
}

// The pin joint is deleted by the world if its ground body is removed, so check it still exists
bool PlayerCharacter::foot_pin_alive(bool left) const
{
    JointId pin = left ? foot_pin_joint_l : foot_pin_joint_r;
    return pe->joint_valid(pin) && pe->joint_def(pin).body_b == foot_id(left);
}

bool PlayerCharacter::pin_to_dynamic(bool left, const RaycastHit& hit)
{
    uint32_t         foot   = foot_id(left);
    uint32_t         gid    = hit.body_id;
    const RigidBody& ground = pe->world.bodies[gid];
    const RigidBody& frb    = pe->world.bodies[foot];

    // end early if much lighter
    if (ground.mass < pin_min_mass_ratio * player_mass()) return false;

    // Don't land on a surface moving away from the foot (velocity of the surface point, not the body's center)
    // TODO: change pinning to dynamic method
    glm::vec2 n       = hit.normal;
    glm::vec2 r       = hit.point - glm::vec2(ground.position);
    glm::vec2 v_point = glm::vec2(ground.velocity) + ground.velocity.z * glm::vec2(-r.y, r.x);
    glm::vec2 v_rel   = glm::vec2(frb.velocity) - v_point;
    if (glm::dot(v_rel, n) > pin_land_sep_speed) return false;

    // Too steep to stand on
    if (std::acos(std::clamp(-n.y, -1.f, 1.f)) > pin_max_slope) return false;

    if (!snap_foot_to_ground(left)) return false;

    // The weld replaces the foot/ground contact (jointed bodies never collide)
    JointDef def;
    def.type   = JointType::Weld;
    def.body_a = gid;
    def.body_b = foot;
    foot_pin_joint(left)  = pe->add_joint(def);
    foot_pin_normal(left) = glm::rotate(n, -ground.position.z);
    rebase_dynamic_pin(left);

    (left ? foot_pinned_l : foot_pinned_r) = true;
    return true;
}

// Re-anchor the pin joint at the foot's current pose (after landing or turning around)
void PlayerCharacter::rebase_dynamic_pin(bool left)
{
    JointId pin = foot_pin_joint(left);
    if (!pe->joint_valid(pin)) return;
    const JointDef&  def    = pe->joint_def(pin);
    const RigidBody& ground = pe->world.bodies[def.body_a];
    const RigidBody& frb    = pe->world.bodies[def.body_b];
    pe->set_joint_anchors(pin, glm::rotate(glm::vec2(frb.position) - glm::vec2(ground.position), -ground.position.z),
                          glm::vec2(0.f));
    pe->set_joint_target_angle(pin, ground.position.z - frb.position.z);
}

bool PlayerCharacter::dynamic_pin_should_release(bool left)
{
    JointId          pin    = foot_pin_joint(left);
    const RigidBody& ground = pe->world.bodies[pe->joint_def(pin).body_a];

    glm::vec2 n = glm::rotate(foot_pin_normal(left), ground.position.z);
    if (std::acos(std::clamp(-n.y, -1.f, 1.f)) > pin_max_slope) return true;

    float     weight = player_mass() * std::abs(pe->world.gravity);
    glm::vec2 f      = pe->get_joint_force(pin);   // force on the foot
    float     fn     = glm::dot(f, n);
    float     ft     = std::abs(glm::dot(f, glm::vec2(-n.y, n.x)));

    if (fn < -pin_max_tension * weight) return true;
    if (ft > pin_friction * std::max(fn, 0.f) + pin_friction_slack * weight) return true;
    return false;
}

bool PlayerCharacter::movable_limb(uint32_t id) const
{
    if (id == INVALID || pe->world.bodies[id].inv_mass <= 0.f) return false;
    // A foot jointed to a moving body moves with that body, not with the player
    if (foot_pin_joint_l && id == foot_id(true))  return false;
    if (foot_pin_joint_r && id == foot_id(false)) return false;
    return true;
}

float PlayerCharacter::player_mass() const
{
    float mass = 0.f;
    for (uint32_t id : limbs)
        if (id != INVALID) mass += pe->world.bodies[id].mass;
    // statically pinned feet report 0 mass
    if (foot_pinned_l && !foot_pin_joint_l) mass += foot_dyn_mass_l;
    if (foot_pinned_r && !foot_pin_joint_r) mass += foot_dyn_mass_r;
    return mass;
}

// Average velocity of the surface points the feet are planted on (zero on static ground)
glm::vec2 PlayerCharacter::support_velocity() const
{
    glm::vec2 v {};
    int       count = 0;
    for (JointId pin : { foot_pin_joint_l, foot_pin_joint_r }) {
        if (!pe->joint_valid(pin)) continue;
        const JointDef&  def = pe->joint_def(pin);
        const RigidBody& g   = pe->world.bodies[def.body_a];
        glm::vec2 r = glm::rotate(def.anchor_a, g.position.z);
        v += glm::vec2(g.velocity) + g.velocity.z * glm::vec2(-r.y, r.x);
        count++;
    }
    return count ? v / (float)count : v;
}

// Give the dynamic bodies the player stands on the reaction to an impulse the player gave itself
void PlayerCharacter::push_supports(glm::vec2 impulse)
{
    int count = (foot_pin_joint_l ? 1 : 0) + (foot_pin_joint_r ? 1 : 0);
    if (count == 0) return;
    glm::vec2 j = -impulse / (float)count;
    for (JointId pin : { foot_pin_joint_l, foot_pin_joint_r }) {
        if (!pe->joint_valid(pin)) continue;
        const JointDef& def = pe->joint_def(pin);
        RigidBody&      g   = pe->world.bodies[def.body_a];
        if (g.inv_mass <= 0.f) continue;
        glm::vec2 r = glm::rotate(def.anchor_a, g.position.z);
        g.velocity.x += j.x * g.inv_mass;
        g.velocity.y += j.y * g.inv_mass;
        g.velocity.z += (r.x * j.y - r.y * j.x) * g.inv_inertia;
    }
}

// Step targets on dynamic bodies are kept in that body's frame so they ride along with it
void PlayerCharacter::set_step_target(bool left, const RaycastHit& hit)
{
    step_target(left) = hit.point;
    (left ? step_target_angle_l : step_target_angle_r) = std::atan2(hit.normal.x, -hit.normal.y);
    uint32_t&        body  = left ? step_target_body_l  : step_target_body_r;
    glm::vec2&       local = left ? step_target_local_l : step_target_local_r;
    const RigidBody& g     = pe->world.bodies[hit.body_id];
    if (g.inv_mass > 0.f) {
        body  = hit.body_id;
        local = glm::rotate(hit.point - glm::vec2(g.position), -g.position.z);
    } else {
        body = INVALID;
    }
}

void PlayerCharacter::track_step_targets()
{
    for (bool left : { true, false }) {
        uint32_t& body = left ? step_target_body_l : step_target_body_r;
        if (body == INVALID) continue;
        if (body >= pe->world.bodies.size() || !pe->world.active[body]) { body = INVALID; continue; }
        const RigidBody& g = pe->world.bodies[body];
        step_target(left) = glm::vec2(g.position) +
                            glm::rotate(left ? step_target_local_l : step_target_local_r, g.position.z);
    }
}

void PlayerCharacter::update_facing()
{
    float dx = aim_pos.x - position().x;
    if      (dx < -turn_deadzone) set_facing(-1.f);
    else if (dx >  turn_deadzone) set_facing( 1.f);
}

// Turn around by mirroring the whole character about the torso's vertical axis. Bodies,
// joint anchors, solver impulses and controller state are all mirrored together so every
// constraint stays satisfied and nothing snaps
void PlayerCharacter::set_facing(float dir)
{
    if (!is_valid() || dir == facing_dir) return;
    facing_dir = dir;

    float cx       = position().x;
    auto  mirror_x = [cx](glm::vec2& p) { p.x = 2.f * cx - p.x; };
    auto  mirror_v = [cx](glm::vec3& p) { p.x = 2.f * cx - p.x; p.z = -p.z; };

    float mass = 0.f, vel_x = 0.f;
    for (uint32_t id : limbs) {
        if (id == INVALID) continue;
        const RigidBody& rb = pe->world.bodies[id];
        mass  += rb.mass;
        vel_x += rb.mass * rb.velocity.x;
    }
    if (mass > 0.f) vel_x /= mass;

    for (uint32_t id : limbs) {
        if (id == INVALID) continue;
        RigidBody& rb = pe->world.bodies[id];
        mirror_v(rb.position);
        if (rb.inv_mass > 0.f)
            rb.velocity.x = 2.f * vel_x - rb.velocity.x;
        rb.velocity.z = -rb.velocity.z;
        pe->mirror_body_x(id);   // sprite, COM and collision polygon
        // Swap near/far render layers: the side facing the camera changes
        if      (rb.draw_layer == 1) rb.draw_layer = 3;
        else if (rb.draw_layer == 3) rb.draw_layer = 1;
    }

    for (JointId j : joint_ids) {
        if (!pe->joint_valid(j)) continue;
        const JointDef& def = pe->joint_def(j);
        pe->set_joint_anchors(j, { -def.anchor_a.x, def.anchor_a.y }, { -def.anchor_b.x, def.anchor_b.y });
        pe->set_joint_target_angle(j, -def.target_angle);
    }
    torso_goal = -torso_goal;
    if (pe->joint_valid(torso_anchor))
        pe->set_joint_target_angle(torso_anchor, -pe->joint_def(torso_anchor).target_angle);

    for (float& a : joint_goal_angle) a = -a;
    for (LegPose* p : { &leg_angle_l, &leg_angle_r, &leg_target_l, &leg_target_r,
                        &stance_phase_start, &swing_phase_start }) {
        p->thigh = -p->thigh;
        p->lower = -p->lower;
    }
    foot_angle_l = -foot_angle_l;
    foot_angle_r = -foot_angle_r;
    for (float* a : { &arm_shoulder_rest, &arm_elbow_rest, &arm_wrist_rest,
                      &arm_shoulder_rest_r, &arm_elbow_rest_r, &arm_wrist_rest_r })
        *a = -*a;
    arm_elbow_side = -arm_elbow_side;

    for (glm::vec2* p : { &left_step_target, &right_step_target })
        mirror_x(*p);
    step_target_angle_l = -step_target_angle_l;
    step_target_angle_r = -step_target_angle_r;
    standing_center_x = 2.f * cx - standing_center_x;
    stance_hip_x      = 2.f * cx - stance_hip_x;
    step_target_body_l = step_target_body_r = INVALID;
    settle_active      = false;

    // replant feet when mirroring to avoid clipping feet through walls and other weird situations 
    for (bool left : { true, false }) {
        if (!foot_anchored(left)) continue;
        release_anchor(left);
        auto clearance = sole_clearance(left, foot_pin_snap_dist);
        if (clearance && *clearance >= -foot_pin_snap_dist)
            anchor_foot(left);
    }
}

// gap between the foot and the ground, if the foot is within a given distance
// TODO: this function may need some cleanup. the current method has too many cases
std::optional<float> PlayerCharacter::sole_clearance(bool left, float max_dist, RaycastHit* hit_out) const
{
    uint32_t foot = foot_id(left);
    if (foot == INVALID) return std::nullopt;
    const RigidBody& rb = pe->world.bodies[foot];
    if (rb.shape.empty()) return std::nullopt;

    constexpr float CAST_ABOVE = 3.f;
    float sole_y = -std::numeric_limits<float>::infinity();   
    for (const glm::vec2& v : rb.shape) sole_y = std::max(sole_y, v.y);

    glm::vec2 pos = glm::vec2(rb.position);
    std::optional<float> best;
    for (const glm::vec2& v : rb.shape) {
        if (v.y < sole_y - 0.5f) continue;
        glm::vec2 w      = pos + glm::rotate(v, rb.position.z);
        glm::vec2 origin = w - glm::vec2(0.f, CAST_ABOVE);
        auto      hit    = pe->raycast(origin, glm::vec2(0.f, 1.f), CAST_ABOVE + max_dist, PLAYER_MASK);

        // avoid starting a ray inside the ground
        constexpr float MAX_DUG_IN = 8.f;
        if (auto up = pe->raycast(origin, glm::vec2(0.f, -1.f), MAX_DUG_IN, PLAYER_MASK)) {
            auto below = pe->raycast(origin, glm::vec2(0.f, 1.f), STEP_RAY_DIST, PLAYER_MASK);
            if (below && below->body_id == up->body_id)
                hit = pe->raycast(glm::vec2(origin.x, up->point.y - 0.5f), glm::vec2(0.f, 1.f), 1.f, PLAYER_MASK);
        }
        if (!hit.has_value()) continue;
        // Too steep to count as ground
        if (std::acos(std::clamp(-hit.value().normal.y, -1.f, 1.f)) > pin_max_slope) continue;
        float gap = hit.value().point.y - w.y;
        if (best && gap >= *best) continue;
        best = gap;
        if (hit_out) *hit_out = hit.value();
    }
    return best;
}

bool PlayerCharacter::snap_foot_to_ground(bool left)
{
    RaycastHit ground {};
    auto clearance = sole_clearance(left, foot_pin_snap_dist, &ground);
    if (!clearance.has_value()) return false;

    // rotate the foot to the ground normal
    RigidBody& rb    = pe->world.bodies[foot_id(left)];
    glm::vec3  saved = rb.position;
    glm::vec2  n     = ground.normal;
    float      turn  = wrap_angle(std::atan2(n.x, -n.y) - rb.position.z);
    glm::vec2  ankle = ankle_position(left);
    glm::vec2  rel   = glm::rotate(glm::vec2(rb.position) - ankle, turn);
    rb.position      = glm::vec3(ankle + rel, rb.position.z + turn);
    clearance        = sole_clearance(left, foot_pin_snap_dist);
    if (!clearance.has_value()) { rb.position = saved; return false; }

    rb.position.y += clearance.value();
    return true;
}

bool PlayerCharacter::foot_grounded(bool left) const
{
    return (left ? foot_pinned_l : foot_pinned_r) || sole_clearance(left, foot_ground_dist).has_value();
}


// Move an angle toward target along the shortest arc, by at most max_delta
static void step_angle(float& tracked, float target, float max_delta)
{
    float diff = std::atan2(std::sin(target - tracked), std::cos(target - tracked));
    tracked += std::clamp(diff, -max_delta, max_delta);
}

// step angle from leg angles pointing straight down
static void step_leg_angle(float& tracked, float target, float max_delta)
{
    tracked = wrap_angle(tracked);
    tracked += std::clamp(wrap_angle(target) - tracked, -max_delta, max_delta);
}

// exponential angle interpolation
static void ease_angle(float& tracked, float target, float rate, float max_speed, float dt)
{
    float diff = std::atan2(std::sin(target - tracked), std::cos(target - tracked));
    float step = diff * (1.f - std::exp(-rate * dt));
    tracked = wrap_angle(tracked + std::clamp(step, -max_speed * dt, max_speed * dt));
}

static LegPose solve_leg_ik(glm::vec2 hip, glm::vec2 ankle_target, float knee_dir = 1.f)
{
    glm::vec2 diff  = ankle_target - hip;
    float dist      = std::clamp(glm::length(diff),
                                 std::abs(THIGH_LEN - LOWER_LEN) + 0.01f,
                                 THIGH_LEN + LOWER_LEN - 0.01f);
    float cos_a     = (THIGH_LEN*THIGH_LEN + dist*dist - LOWER_LEN*LOWER_LEN) / (2.f * THIGH_LEN * dist);
    float alpha     = std::acos(std::clamp(cos_a, -1.f, 1.f));
    float chain_phi = std::atan2(-diff.x, diff.y);
    float thigh_angle = chain_phi - knee_dir * alpha;

    glm::vec2 knee = hip + glm::vec2(-THIGH_LEN * std::sin(thigh_angle),
                                      THIGH_LEN * std::cos(thigh_angle));
    glm::vec2 ld   = ankle_target - knee;
    return { thigh_angle, std::atan2(-ld.x, ld.y) };
}

void PlayerCharacter::apply_inputs(float md, bool walk, bool jmp, glm::vec2 aim)
{
    input_move_dir = md;
    move_dir = (md == 0.f && anim_state == AnimationState::Walking) ? step_commit_dir : md;
    walking  = walk;
    jump     = jmp;
    aim_pos  = aim;
}

void PlayerCharacter::animate_left_arm()
{
    bool hold = support_arm_hold || (support_arm_hold_walk_stand && (anim_state == AnimationState::Walking ||
                                                                     anim_state == AnimationState::Standing));
    if (hold) hold_support_arm();
    else      swing_left_arm();
}

void PlayerCharacter::swing_left_arm()
{
    if (!is_valid()) return;
    float torso_angle = pe->get_rotation(limbs[(size_t)Limb::Torso]);

    bool  running  = anim_state == AnimationState::Running;
    bool  standing = anim_state == AnimationState::Standing;
    bool  gait     = running || standing || anim_state == AnimationState::Walking
                  || anim_state == AnimationState::Climbing;
    float swing    = !gait ? 0.f : running ? arm_swing_run : arm_swing_walk;
    float bend     = running ? arm_swing_elbow_run : standing ? arm_swing_elbow_stand : arm_swing_elbow_walk;

    float rel = swing * wrap_angle(leg_angle_r.thigh - torso_angle);
    if (rel * facing_dir > 0.f) rel *= arm_swing_back_scale;
    float ua = torso_angle + rel;
    float fa = ua - facing_dir * bend;

    float max_delta = arm_angle_speed * pe->world.last_dt;
    auto step = [&](float& tracked, Joint jnt, float target) {
        step_angle(tracked, target, max_delta);
        joint_goal_angle[(size_t)jnt] = tracked;
    };

    step(arm_shoulder_rest, Joint::ShoulderL, torso_angle - ua);
    step(arm_elbow_rest,    Joint::ElbowL,    ua - fa);
    step(arm_wrist_rest,    Joint::WristL,    0.f);
}

void PlayerCharacter::hold_support_arm()
{
    if (!is_valid()) return;
    glm::vec2 torso_pos   = pe->get_position(limbs[(size_t)Limb::Torso]);
    float     torso_angle = pe->get_rotation(limbs[(size_t)Limb::Torso]);

    glm::vec2 shoulder_l = torso_pos + glm::rotate(glm::vec2(-facing_dir * SHOULDER_X, SHOULDER_Y), torso_angle);

    float     right_upper_arm_angle = pe->get_rotation(limbs[(size_t)Limb::UpperArmR]);
    glm::vec2 upper_arm_r_pos       = pe->get_position(limbs[(size_t)Limb::UpperArmR]);
    glm::vec2 elbow_r = upper_arm_r_pos + glm::rotate(glm::vec2(0.f, UPPER_ARM_MID), right_upper_arm_angle);

    float     ua        = right_upper_arm_angle + facing_dir * support_arm_offset_angle;
    glm::vec2 elbow_l    = shoulder_l + glm::vec2(-UPPER_ARM_LEN * std::sin(ua), UPPER_ARM_LEN * std::cos(ua));
    glm::vec2 ld         = elbow_r - elbow_l;
    float     fa         = std::atan2(-ld.x, ld.y);

    float target_shoulder = torso_angle - ua;
    float target_elbow    = ua - fa;

    float max_delta = arm_angle_speed * pe->world.last_dt;
    auto step = [&](float& tracked, Joint jnt, float target) {
        step_angle(tracked, target, max_delta);
        joint_goal_angle[(size_t)jnt] = tracked;
    };

    step(arm_shoulder_rest, Joint::ShoulderL, target_shoulder);
    step(arm_elbow_rest,    Joint::ElbowL,    target_elbow);
    step(arm_wrist_rest,    Joint::WristL,    0.f);
}

void PlayerCharacter::animate_right_arm()
{
    if (!is_valid()) return;
    glm::vec2 torso_pos   = pe->get_position(limbs[(size_t)Limb::Torso]);
    float     torso_angle = pe->get_rotation(limbs[(size_t)Limb::Torso]);

    glm::vec2 shoulder_r = torso_pos + glm::rotate(glm::vec2(facing_dir * SHOULDER_X, SHOULDER_Y), torso_angle);

    // Project a virtual target far along the shoulder→mouse direction (avoid weird IK arm angles)
    glm::vec2 raw_dir = aim_pos - shoulder_r;
    float     raw_len = glm::length(raw_dir);
    glm::vec2 aim_dir = (raw_len > 0.001f) ? raw_dir / raw_len : glm::vec2(1.f, 0.f);
    glm::vec2 virtual_target = shoulder_r + aim_dir * 500.f;

    auto [ua, fa] = solve_arm_ik(shoulder_r, virtual_target, arm_elbow_side);

    float target_shoulder = torso_angle - ua;
    float target_elbow    = ua - fa;

    float max_delta = arm_angle_speed * pe->world.last_dt;
    auto step = [&](float& tracked, Joint jnt, float target) {
        step_angle(tracked, target, max_delta);
        joint_goal_angle[(size_t)jnt] = tracked;
    };

    step(arm_shoulder_rest_r, Joint::ShoulderR, target_shoulder);
    step(arm_elbow_rest_r,    Joint::ElbowR,    target_elbow);
    step(arm_wrist_rest_r,    Joint::WristR,    0.f);
}

void PlayerCharacter::apply_joint_goals()
{
    if (!is_valid()) return;
    for (size_t i = 0; i < (size_t)Joint::Count; ++i) {
        if (!pe->joint_valid(joint_ids[i])) continue;
        // Limits are authored facing right; mirror them when facing left
        float lo = facing_dir > 0.f ? joint_angle_min[i] : -joint_angle_max[i];
        float hi = facing_dir > 0.f ? joint_angle_max[i] : -joint_angle_min[i];
        float goal = wrap_angle(joint_goal_angle[i]);
        if (joint_limited[i]) goal = std::clamp(goal, lo, hi);
        pe->set_joint_target_angle(joint_ids[i], goal);
        pe->set_joint_spring(joint_ids[i], joint_bend_hz, joint_bend_damping_ratio,
                             joint_bend_max_accel * pe->joint_angular_mass(joint_ids[i]));
    }

    if (pe->joint_valid(torso_anchor)) {
        pe->set_joint_target_angle(torso_anchor, torso_goal);
        pe->set_joint_spring(torso_anchor, joint_bend_hz, joint_bend_damping_ratio,
                             joint_bend_max_accel * pe->joint_angular_mass(torso_anchor));
    }
}

std::pair<float,float> PlayerCharacter::solve_arm_ik(glm::vec2 shoulder, glm::vec2 target, float& elbow_side)
{
    glm::vec2 diff = target - shoulder;
    float dist = std::clamp(glm::length(diff),
                            std::abs(UPPER_ARM_LEN - FOREARM_LEN) + 0.01f,
                            UPPER_ARM_LEN + FOREARM_LEN - 0.01f);
    float cos_a = (UPPER_ARM_LEN*UPPER_ARM_LEN + dist*dist - FOREARM_LEN*FOREARM_LEN)
                  / (2.f * UPPER_ARM_LEN * dist);
    float alpha = std::acos(std::clamp(cos_a, -1.f, 1.f));
    float phi   = std::atan2(-diff.x, diff.y);

    for (int s : {(int)elbow_side, -(int)elbow_side}) {
        float ua_a  = phi + s * alpha;
        glm::vec2 elbow = shoulder + glm::vec2(-UPPER_ARM_LEN * std::sin(ua_a),
                                                UPPER_ARM_LEN * std::cos(ua_a));
        if (elbow.y >= shoulder.y) {
            elbow_side = (float)s;
            glm::vec2 ld = target - elbow;
            return { ua_a, std::atan2(-ld.x, ld.y) };
        }
    }
    float ua_a  = phi - elbow_side * alpha;
    glm::vec2 elbow = shoulder + glm::vec2(-UPPER_ARM_LEN * std::sin(ua_a),
                                            UPPER_ARM_LEN * std::cos(ua_a));
    glm::vec2 ld    = target - elbow;
    return { ua_a, std::atan2(-ld.x, ld.y) };
}

void PlayerCharacter::animate_leg_fk(Joint hip, Joint knee, Joint ankle,
                                      float parent_angle,
                                      float thigh_angle, float lower_angle, float foot_angle)
{
    set_rest_angle(hip,   parent_angle, thigh_angle);
    set_rest_angle(knee,  thigh_angle,  lower_angle);
    set_rest_angle(ankle, lower_angle,  foot_angle);
}

glm::vec2 PlayerCharacter::hip_position(bool left) const
{
    return position() + glm::rotate(glm::vec2(side_x(left) * HIP_X, HIP_Y), rotation());
}

glm::vec2 PlayerCharacter::ankle_position(bool left) const
{
    const RigidBody& foot  = pe->world.bodies[foot_id(left)];
    JointId          ankle = joint_ids[(size_t)(left ? Joint::AnkleL : Joint::AnkleR)];
    glm::vec2 pos = glm::vec2(foot.position);
    return pe->joint_valid(ankle) ? pos + glm::rotate(pe->joint_def(ankle).anchor_b, foot.position.z) : pos;
}

// used to check below player while falling
std::optional<RaycastHit> PlayerCharacter::cast_ground(glm::vec2 origin) const
{
    auto down = pe->raycast(origin, glm::vec2(0.f, 1.f), STEP_RAY_DIST, PLAYER_MASK);
    for (int i = 0; i < 16 && down; i++) {
        auto up = pe->raycast(origin, glm::vec2(0.f, -1.f), STEP_RAY_DIST, PLAYER_MASK);
        if (!up || up->body_id != down->body_id) break;
        origin.y = up->point.y - 0.5f;
        down     = pe->raycast(origin, glm::vec2(0.f, 1.f), STEP_RAY_DIST, PLAYER_MASK);
    }
    return down;
}

// Cast down-rays from x_from toward x_to (inclusive, 1 unit apart) and store the
// first ground hit as this foot's step target. 
bool PlayerCharacter::scan_step_target(bool left, float x_from, float x_to, bool limit)
{
    RaycastHit stance {};
    bool  have_stance = limit && sole_clearance(!left, 4.f, &stance);
    float origin_y = position().y + standing_origin_y;
    float dir      = x_to < x_from ? -1.f : 1.f;
    for (float x = x_from; dir * (x_to - x) >= 0.f; x += dir) {
        glm::vec2 origin = glm::vec2(x, origin_y);
        auto hit = cast_ground(origin);
        DebugDraw::get().line(origin, hit.has_value() ? hit.value().point : origin + glm::vec2(0.f, STEP_RAY_DIST),
                               hit.has_value() ? 0x00FFFFFF : 0xFF00FFFF);
        if (!hit.has_value()) continue;
        if (limit) {
            if (std::acos(std::clamp(-hit->normal.y, -1.f, 1.f)) > step_max_slope) continue;
            if (have_stance && stance.point.y - hit->point.y > step_max_rise)    continue;   // y points down
        }

        set_step_target(left, hit.value());
        return true;
    }
    return false;
}

bool PlayerCharacter::foot_near_step_target(bool left)
{
    return glm::length(pe->get_position(foot_id(left)) - step_target(left)) <= foot_land_dist;
}

// Height of the swing foot's next foothold above the ground the stance foot stands on
float PlayerCharacter::step_rise(bool swing_left) const
{
    RaycastHit hit {};
    if (!sole_clearance(!swing_left, 4.f, &hit)) return 0.f;
    return hit.point.y - (swing_left ? left_step_target : right_step_target).y;
}

LegPose PlayerCharacter::reach_step_target(glm::vec2 hip, bool left)
{
    return solve_leg_ik(hip, step_target(left) + glm::vec2(0.f, ANKLE_RAISE), facing_dir);
}

static float smooth01(float u)
{
    u = std::clamp(u, 0.f, 1.f);
    return u * u * (3.f - 2.f * u);
}

LegPose PlayerCharacter::walking_stance_pose(float t, float dt, float travel, float stride,
                                             float period, float hip_height)
{
    constexpr float TWO_PI = 6.2831853f;
    glm::vec2 ankle = ankle_position(stance_left);
    float     reach = (THIGH_LEN + LOWER_LEN) * 0.98f;

    float limit     = std::sqrt(std::max(reach * reach - hip_height * hip_height, 0.f));
    float along     = (stance_hip_x - ankle.x) * travel;   // how far the hip goal has passed the foot
    float time_left = period * (1.f - t);
    float speed     = stride / std::max(period, 1e-3f);
    if (time_left > dt) speed = std::min(speed, std::max(limit - along, 0.f) / time_left);

    float     bob  = walk_hip_bob * 0.5f * (1.f - std::cos(TWO_PI * t));
    glm::vec2 want { stance_hip_x + travel * speed * dt,
                     glm::mix(stance_hip_y0, ankle.y - hip_height, smooth01(t)) - bob };

    float dy     = ankle.y - want.y;
    float max_dx = std::max(std::sqrt(std::max(reach * reach - dy * dy, 0.f)), along);
    if ((want.x - ankle.x) * travel > max_dx) want.x = ankle.x + travel * max_dx;
    stance_hip_x = want.x;

    return solve_leg_ik(want, ankle, facing_dir);
}

LegPose PlayerCharacter::walking_swing_pose(bool swing_left, float t)
{
    glm::vec2 target = step_target(swing_left) + glm::vec2(0.f, ANKLE_RAISE);
    glm::vec2 hip    = hip_position(swing_left);
    float     up     = step_up_blend;      
    float     down   = trail_lift_blend;   

    // Normal step: tuck by 1/3, straighten the calf by 2/3, then swing the straight leg to the target.
    // Step up: tuck sooner with the knee higher, hold the tuck until later, then set the foot onto the step
    // TODO: climbing step needs to be entirely redone.
    float calf  = glm::mix(recovery_bend_angle, step_up_calf_angle, up);
    calf        = glm::mix(calf, step_down_tuck_calf_angle, down);
    float thigh = glm::mix(swing_thigh_forward_angle, step_up_thigh_angle, up);
    if (up > 0.f) {
        float need   = (target.y - step_up_clearance - hip.y) / THIGH_LEN - std::cos(calf);
        float needed = std::acos(std::clamp(need, -1.f, 1.f));
        thigh = std::max(thigh, glm::mix(thigh, std::min(needed, step_up_max_thigh_angle), up));
    }
    float thigh_bent_up = -facing_dir * thigh;
    float lower_bent_up =  facing_dir * calf;
    float tuck_end      = glm::mix(1.f/3.f, step_up_tuck_end,     up);
    float extend_start  = std::max(glm::mix(1.f/3.f, step_up_extend_start, up), tuck_end);
    float place_start   = glm::mix(2.f/3.f, extend_start, up);   // step up: no separate straightening phase

    if (t < tuck_end) {
        float u    = t / std::max(tuck_end, 1e-3f);
        float span = glm::mix(1.f, 0.5f, down);
        float uc   = smooth01(u / span);
        float ut   = smooth01((u - 0.5f * down) / span);
        return { glm::mix(swing_phase_start.thigh, thigh_bent_up, ut),
                 glm::mix(swing_phase_start.lower, lower_bent_up, uc) };
    }

    float   lower_extended = glm::mix(thigh_bent_up, lower_bent_up, up);
    LegPose held { thigh_bent_up, lower_extended };
    if (t < extend_start) return { thigh_bent_up, lower_bent_up };
    if (t < place_start) {
        float u = smooth01((t - extend_start) / std::max(place_start - extend_start, 1e-3f));
        return { thigh_bent_up, glm::mix(lower_bent_up, lower_extended, u) };
    }

    float   u      = smooth01((t - place_start) / std::max(1.f - place_start, 1e-3f));
    LegPose placed = solve_leg_ik(hip, target, facing_dir);
    return { glm::mix(held.thigh, placed.thigh, u), glm::mix(held.lower, placed.lower, u) };
}

// Knees stay bent throughout: the calf trails the thigh by knee_bend
LegPose PlayerCharacter::backward_bent_pose(float thigh, float knee_bend) const
{
    return { thigh, thigh + facing_dir * knee_bend };
}

// Lift the foot up behind, then set it down exactly on the target at the end of the period
LegPose PlayerCharacter::backward_swing_pose(bool swing_left, float t)
{
    LegPose lifted = backward_bent_pose(swing_phase_start.thigh - facing_dir * backward_swing_lift_angle,
                                        backward_swing_knee_bend);

    if (t < 1.f/3.f) {
        float t3 = smooth01(t / (1.f/3.f));
        return { glm::mix(swing_phase_start.thigh, lifted.thigh, t3),
                 glm::mix(swing_phase_start.lower, lifted.lower, t3) };
    }
    float   t3     = smooth01((t - 1.f/3.f) / (2.f/3.f));
    LegPose placed = solve_leg_ik(hip_position(swing_left), step_target(swing_left) + glm::vec2(0.f, ANKLE_RAISE),
                                  facing_dir);
    return { glm::mix(lifted.thigh, placed.thigh, t3), glm::mix(lifted.lower, placed.lower, t3) };
}

LegPose PlayerCharacter::crouch_pose() const
{
    float thigh = -facing_dir * jump_squat_thigh_angle;
    return { thigh, thigh + facing_dir * jump_squat_knee_bend };
}

LegPose PlayerCharacter::air_pose(bool left) const
{
    bool  rising = fall_time < jump_fall_delay;   // keep the tuck for a moment after the peak
    float raise  = rising ? (left ? jump_rise_thigh_l : jump_rise_thigh_r)
                          : (left ? jump_fall_thigh_l : jump_fall_thigh_r);
    float bend   = rising ? jump_rise_knee_bend : jump_fall_knee_bend;
    float thigh  = -facing_dir * raise;
    return { thigh, thigh + facing_dir * bend };
}

// Stepping off an edge: the trailing leg swings forward under the hip and both legs reach down for the landing
LegPose PlayerCharacter::fall_pose(bool left) const
{
    if (!fall_stepped_off || (!grounded_l && !grounded_r && air_time >= fall_step_off_pose_time)) {
        float thigh = -facing_dir * (left ? jump_fall_thigh_l : jump_fall_thigh_r);
        return { thigh, thigh + facing_dir * jump_fall_knee_bend };
    }
    float thigh = -facing_dir * (left == fall_lead_left ? fall_front_thigh_angle : fall_back_thigh_angle);
    return { thigh, thigh + facing_dir * fall_knee_bend };
}

// Search for the swing foot's next step. With no ground at all (an edge), keep the foot swinging
void PlayerCharacter::find_swing_foothold(bool swing_left, float search_x, float search_to)
{
    bool found = scan_step_target(swing_left, search_x, search_to, true);
    if (!found) found = scan_step_target(swing_left, search_to, pe->get_position(foot_id(!swing_left)).x, true);
    if (!found) found = scan_step_target(swing_left, search_x, search_to);
    glm::vec2 hip   = hip_position(swing_left);
    float     reach = THIGH_LEN + LOWER_LEN;
    no_foothold      = !found;
    foothold_too_low = found && step_target(swing_left).y - hip.y > reach + fall_reach_margin;
    if (no_foothold) aim_swing_ahead(swing_left, search_x);
}

// Point the swing foot at a spot ahead at leg's length, for when there's nothing reachable to step on
void PlayerCharacter::aim_swing_ahead(bool swing_left, float search_x)
{
    step_target(swing_left) = glm::vec2(search_x, hip_position(swing_left).y + THIGH_LEN + LOWER_LEN);
    (swing_left ? step_target_body_l : step_target_body_r) = INVALID;
    (swing_left ? step_target_angle_l : step_target_angle_r) = 0.f;
}

void PlayerCharacter::begin_gait_phase()
{
    stance_phase_start = leg_angle(stance_left);
    swing_phase_start  = leg_angle(!stance_left);
    swing_start_y      = pe->get_position(foot_id(!stance_left)).y;
    stance_hip_x       = hip_position(stance_left).x;
    stance_hip_y0      = hip_position(stance_left).y;
}

// ── update() stages ───────────────────────────────────────────────────────────

void PlayerCharacter::update_standing_anchors()
{
    gait_timer = 0.f;

    if (foot_anchored_l || foot_anchored_r) return;
    anchor_grounded_feet();
    begin_gait_phase();
}

void PlayerCharacter::anchor_grounded_feet()
{
    for (bool left : { true, false })
        if (grounded(left) && !foot_anchored(left))
            anchor_foot(left);
}

AnimationState PlayerCharacter::next_animation_state() const
{
    bool on_ground = grounded_l || grounded_r;

    if (jump_launched)
        return (anim_state == AnimationState::JumpSquat && squat_from_run) ? AnimationState::Running
                                                                          : AnimationState::Jumping;
    if (anim_state == AnimationState::Jumping && state_time < JUMP_ANIMATION_LENGTH)
        return AnimationState::Jumping;

    if ((anim_state == AnimationState::Walking || anim_state == AnimationState::Climbing) &&
        no_foothold && !foot_pinned_l && !foot_pinned_r)
        return AnimationState::Falling;
    if (anim_state == AnimationState::Falling && (!on_ground || state_time < fall_min_time))
        return AnimationState::Falling;

    if (!on_ground) {
        if (anim_state == AnimationState::Jumping || anim_state == AnimationState::Airborne)
            return AnimationState::Airborne;
        float delay = anim_state == AnimationState::Running ? run_airborne_delay : AIRBORNE_DELAY;
        if (air_time >= delay)
            return AnimationState::Falling;
        return anim_state;
    }
    // A running jump stays a run until the leading foot lands, even if the feet still read as grounded at takeoff
    if (anim_state == AnimationState::Running && run_jump_air)
        return AnimationState::Running;

    if (anim_state == AnimationState::Jumping || anim_state == AnimationState::Airborne ||
        anim_state == AnimationState::Falling)
        return AnimationState::Landing;
    if (anim_state == AnimationState::Landing && state_time < LANDING_ANIMATION_LENGTH)
        return AnimationState::Landing;
    if (jump_timer > 0.f && (anim_state != AnimationState::Running || (will_jump && any_foot_pinned())))
        return AnimationState::JumpSquat;
    // Input released mid-step: finish the step before stopping
    if (anim_state == AnimationState::Walking && step_commit_dir != 0.f && input_move_dir == 0.f)
        return AnimationState::Walking;
    if (on_ground_gait() && move_dir * facing_dir > 0.f) {
        bool climbing = anim_state == AnimationState::Climbing;
        bool steep    = climb_angle_ahead >= (climbing ? climb_exit_angle : climb_enter_angle) &&
                        climb_goal_below  <= climb_goal_below_torso + (climbing ? climb_goal_hysteresis : 0.f);
        if (steep && !climbing && at_step_boundary()) return AnimationState::Climbing;
        if (climbing && (steep || !at_step_boundary()))  return AnimationState::Climbing;
    }
    if (anim_state == AnimationState::Running && run_wants_change()) {
        if (!run_neutral_ready || wants_turn()) return AnimationState::Running;
        return move_dir == 0.f ? AnimationState::Standing : AnimationState::Walking;
    }
    if (move_dir == 0.f)
        return AnimationState::Standing;
    return (walking || walking_backward()) ? AnimationState::Walking : AnimationState::Running;
}

void PlayerCharacter::update_animation_state(float dt)
{
    state_time += dt;

    AnimationState next = next_animation_state();
    if (next == anim_state) return;

    bool to_grounded = next == AnimationState::Standing || next == AnimationState::Walking ||
                       next == AnimationState::Running  || next == AnimationState::JumpSquat ||
                       next == AnimationState::Climbing;
    if (on_ground_gait() && to_grounded && !can_transition())
        return;

    enter_animation_state(next);
}

bool PlayerCharacter::on_ground_gait() const
{
    return anim_state == AnimationState::Standing || anim_state == AnimationState::Walking ||
           anim_state == AnimationState::Running  || anim_state == AnimationState::Climbing;
}

void PlayerCharacter::enter_animation_state(AnimationState next)
{
    AnimationState prev = anim_state;
    bool launched   = jump_launched;
    anim_state      = next;
    state_time      = 0.f;
    jump_launched   = false;
    step_commit_dir = 0.f;
    swing_lifted    = false;
    no_foothold     = false;
    foothold_too_low = false;
    stepping_down   = false;
    run_jump_air    = false;
    run_neutral_ready = false;
    settle_active   = false;

    switch (next) {
    case AnimationState::Standing:
        begin_standing();
        torso_goal = rotation();
        break;
    case AnimationState::Climbing: {
        gait_timer = 0.f;
        if (foot_anchored_l != foot_anchored_r)
            stance_left = foot_anchored_l;
        else if (foot_anchored_l)
            stance_left = (pe->get_position(foot_id(true)).x - pe->get_position(foot_id(false)).x) * facing_dir > 0.f;
        else
            stance_left = grounded_l || !grounded_r;
        if (!foot_anchored(stance_left) && grounded(stance_left))
            anchor_foot(stance_left);
        begin_gait_phase();
        break;
    }
    case AnimationState::Walking:
        gait_timer   = 0.f;
        gait_elapsed = 0.f;
        step_history_count = 0;
        gait_dir     = move_dir > 0.f ? 1.f : move_dir < 0.f ? -1.f : 0.f;
        if (foot_anchored_l != foot_anchored_r) stance_left = foot_anchored_l;
        else if (foot_anchored_l)               stance_left = last_step_left;
        begin_gait_phase();
        break;
    case AnimationState::Running:
        if (launched && prev == AnimationState::JumpSquat) begin_run_jump();
        else                                               begin_run_cycle();
        break;
    case AnimationState::JumpSquat: {
        squat_vel_x  = com_velocity_x();
        squat_from_run = prev == AnimationState::Running;
        squat_moving = (prev == AnimationState::Running || prev == AnimationState::Walking)
                    && std::abs(squat_vel_x) > run_stop_speed;
        if (!squat_moving) {
            anchor_grounded_feet();
            break;
        }
        // Moving: squat on the planted foot only, keeping it anchored
        if (foot_anchored_l != foot_anchored_r) squat_left = foot_anchored_l;
        else if (foot_anchored_l)               squat_left = stance_left;
        else                                    squat_left = grounded_l || !grounded_r;
        if (!foot_anchored(squat_left) && grounded(squat_left))
            anchor_foot(squat_left);
        release_anchor(!squat_left);
        break;
    }
    case AnimationState::Landing:
        anchor_grounded_feet();
        torso_goal = rotation();
        break;
    case AnimationState::Jumping:
    case AnimationState::Airborne:
        release_anchor(true);
        release_anchor(false);
        break;
    case AnimationState::Falling: {
        release_anchor(true);
        release_anchor(false);
        float vx = com_velocity_x();
        fall_dir = move_dir != 0.f     ? (move_dir > 0.f ? 1.f : -1.f)
                 : std::abs(vx) > 1.f ? (vx > 0.f ? 1.f : -1.f) : facing_dir;
        fall_lead_left   = (pe->get_position(foot_id(true)).x - pe->get_position(foot_id(false)).x) * facing_dir > 0.f;
        fall_stepped_off = grounded_l || grounded_r;
        if ((prev == AnimationState::Walking || prev == AnimationState::Running) && vx * fall_dir < fall_step_off_speed)
            add_velocity_x(fall_dir * fall_step_off_speed - vx);
        break;
    }
    }
}

void PlayerCharacter::set_animation_goals(float dt)
{
    switch (anim_state) {
    case AnimationState::Standing:
        update_standing(dt);
        break;
    case AnimationState::Walking:
        update_walking(dt);
        break;
    case AnimationState::Climbing:
        update_climbing(dt);
        break;
    case AnimationState::Running:
        update_running(dt);
        break;
    case AnimationState::JumpSquat: {
        if (!squat_moving) {
            anchor_grounded_feet();
            leg_target_l = leg_target_r = crouch_pose();
            break;
        }
        bool plant = squat_left;
        leg_target(plant)  = solve_leg_ik(squat_hip_goal(dt), ankle_position(plant), facing_dir);
        leg_target(!plant) = crouch_pose();
        if (!foot_pinned(plant))
            add_velocity_x(squat_vel_x - com_velocity_x());
        break;
    }
    case AnimationState::Landing:
        anchor_grounded_feet();
        leg_target_l = leg_target_r = crouch_pose();
        break;
    case AnimationState::Jumping:
        if (grounded_l || grounded_r) break;
        [[fallthrough]];
    case AnimationState::Airborne:
        leg_target_l = air_pose(true);
        leg_target_r = air_pose(false);
        break;
    case AnimationState::Falling:
        leg_target_l = fall_pose(true);
        leg_target_r = fall_pose(false);
        break;
    }
}

void PlayerCharacter::begin_standing()
{
    standing_center_x   = position().x;
    standing_front_left = (pe->get_position(foot_id(true)).x - pe->get_position(foot_id(false)).x) * facing_dir > 0.f;
}

float PlayerCharacter::standing_spot_x(bool left) const
{
    float side = left == standing_front_left ? 0.5f : -0.5f;
    return standing_center_x + facing_dir * side * feet_gap;
}

LegPose PlayerCharacter::standing_leg_pose(bool left)
{
    float low_y = -std::numeric_limits<float>::infinity();
    for (bool l : { true, false })
        if (foot_anchored(l) || grounded(l)) low_y = std::max(low_y, ankle_position(l).y);
    if (!std::isfinite(low_y)) return reach_step_target(hip_position(left), left);   // nothing to stand on
    glm::vec2 hip(standing_center_x + side_x(left) * HIP_X, low_y - standing_hip_height);
    return solve_leg_ik(hip, ankle_position(left), facing_dir);
}

void PlayerCharacter::update_standing(float dt)
{
    // Shoved: re-center under wherever we've been pushed to
    if (std::abs(velocity().x) > standing_settle_speed)
        standing_center_x = position().x;

    auto off_spot = [&](bool left) {
        return std::abs(ankle_position(left).x - standing_spot_x(left));
    };

    for (bool left : { true, false })
        if (!(settle_active && settle_left == left) && !foot_anchored(left) && grounded(left))
            anchor_foot(left);

    if (!settle_active) {
        std::optional<bool> foot;
        for (bool left : { true, false })
            if (!grounded(left)) foot = left;
        if (!foot) {
            float worst = settle_tolerance;
            for (bool left : { true, false })
                if (off_spot(left) > worst) { worst = off_spot(left); foot = left; }
        }
        if (foot && foot_pinned(!*foot) && scan_step_target(*foot, standing_spot_x(*foot), standing_spot_x(*foot))) {
            settle_active = true;
            settle_left   = *foot;
            settle_t      = 0.f;
            settle_from   = ankle_position(*foot);
            release_anchor(*foot);
        }
    }

    for (bool left : { true, false }) {
        if (!(settle_active && settle_left == left)) {
            leg_target(left) = standing_leg_pose(left);
            continue;
        }

        settle_t += dt / settle_step_time;
        float     t     = std::min(settle_t, 1.f);
        float     ease  = t * t * (3.f - 2.f * t);
        glm::vec2 land  = step_target(left) + glm::vec2(0.f, ANKLE_RAISE);
        glm::vec2 ankle = glm::mix(settle_from, land, ease)
                        - glm::vec2(0.f, settle_step_lift * std::sin(3.14159265f * t))
                        + glm::vec2(0.f, std::max(settle_t - 1.f, 0.f) * settle_step_lift);

        LegPose pose = solve_leg_ik(hip_position(left), ankle, facing_dir);
        pose.thigh   = std::clamp(wrap_angle(pose.thigh), -settle_max_thigh_angle, settle_max_thigh_angle);
        leg_target(left) = pose;

        if ((settle_t >= 0.5f && grounded(left)) || settle_t >= 2.f) {
            settle_active  = false;
            last_step_left = left;
            anchor_foot(left);
        }
    }

    stance_left = last_step_left;
}

void PlayerCharacter::update_walking(float dt)
{
    float dir = move_dir > 0.f ? 1.f : move_dir < 0.f ? -1.f : 0.f;
    if (dir != 0.f && dir != gait_dir && (gait_dir == 0.f || can_transition())) {
        if (gait_dir != 0.f) {
            if (!grounded(stance_left) && grounded(!stance_left)) stance_left = !stance_left;
            gait_timer    = 0.f;
            gait_elapsed  = 0.f;
            step_history_count = 0;
            swing_lifted  = false;
            stepping_down = false;
            begin_gait_phase();
        }
        gait_dir = dir;
    }
    float travel   = gait_dir != 0.f ? gait_dir : (move_dir > 0.f ? 1.f : -1.f);
    bool  backward = travel * facing_dir < 0.f;
    float period   = std::max((backward && !walking) ? backward_run_step_period
                            : backward               ? backward_step_period : step_period, 1e-3f);
    float stride   = backward ? backward_stride : walk_stride;

    gait_timer    = std::min(gait_timer + dt, period);
    gait_elapsed += dt;
    float t_pre = std::clamp(gait_timer / period, 0.f, 1.f);

    if (t_pre < 2.f/3.f && !foot_anchored(stance_left) && grounded(stance_left))
        anchor_foot(stance_left);

    bool pre_swing_left = !stance_left;
    if (!grounded(pre_swing_left)) swing_lifted = true;

    bool step_down = !no_foothold &&
                     (stepping_down || foothold_too_low || -step_rise(pre_swing_left) > step_down_min_drop);

    float swing_y    = pe->get_position(foot_id(pre_swing_left)).y;
    bool  swing_down = (swing_lifted || t_pre >= 1.f) && grounded(pre_swing_left) &&
        (!step_down || swing_y >= step_target(pre_swing_left).y - foot_land_dist ||
                       swing_y >= pe->get_position(foot_id(stance_left)).y + 1.f);
    bool switched = t_pre >= std::clamp(step_land_window, 0.f, 1.f) &&
                    (swing_down ||
                     (!no_foothold && t_pre >= 1.f && foot_near_step_target(pre_swing_left)));

    if (no_foothold && t_pre >= 2.f/3.f && !switched) release_anchor(stance_left);

    if (switched) {
        if (swing_lifted) {
            last_step_left = pre_swing_left;
            size_t i = step_history_count++ % STEP_HISTORY;
            step_history_time[i]   = gait_elapsed;
            step_history_length[i] = std::abs(pe->get_position(foot_id(pre_swing_left)).x -
                                              pe->get_position(foot_id(stance_left)).x);
        }
        stepping_down = false;
        gait_timer   = 0.f;
        gait_elapsed = 0.f;
        stance_left = !stance_left;
        begin_gait_phase();
        if (swing_lifted) step_commit_dir = 0.f;
        swing_lifted = false;
    }
    if (input_move_dir != 0.f && gait_timer >= step_commit_time)
        step_commit_dir = input_move_dir > 0.f ? 1.f : -1.f;
    bool swing_left = !stance_left;

    if (grounded(stance_left) || no_foothold) release_anchor(swing_left);

    float search_x = hip_position(swing_left).x + travel * 0.5f * stride;
    find_swing_foothold(swing_left, search_x, search_x - travel * swing_search_back);

    if (switched)
        anchor_foot(stance_left);

    // How much this step climbs, and how far the swing foot has to come down from (for the poses)
    auto ramp = [&](float h) {
        return std::clamp((h - step_up_min_rise) / std::max(step_up_full_rise - step_up_min_rise, 0.01f), 0.f, 1.f);
    };
    step_up_blend    = no_foothold ? 0.f : ramp(step_rise(swing_left));
    trail_lift_blend = ramp(pe->get_position(foot_id(stance_left)).y - swing_start_y);

    float t = std::clamp(gait_timer / period, 0.f, 1.f);
    leg_target(stance_left) = walking_stance_pose(t, dt, travel, stride, period,
                                                  backward ? backward_hip_height : walk_hip_height);
    leg_target(swing_left)  = backward ? backward_swing_pose(swing_left, t) : walking_swing_pose(swing_left, t);

    // TODO: fix stepping down logic - doesn't work too well
    stepping_down = t >= 1.f && !no_foothold && (stepping_down || foothold_too_low) && foot_anchored(stance_left);
    if (stepping_down) {
        float     sink   = step_down_sink_speed * step_period / period;
        glm::vec2 ankle  = ankle_position(stance_left);
        glm::vec2 want   = hip_position(stance_left) + glm::vec2(0.f, sink * dt);
        float     lowest = ankle.y - step_down_min_hip_height;
        bool      bottom = want.y >= lowest;
        want.y = std::min(want.y, lowest);
        leg_target(stance_left) = solve_leg_ik(want, ankle, facing_dir);
        if (bottom) {
            release_anchor(stance_left);
            no_foothold = true;
        }
    }
}

void PlayerCharacter::measure_climb_ahead()
{
    climb_angle_ahead = 0.f;
    climb_goal_below  = 1e9f;
    if (move_dir == 0.f || !(grounded_l || grounded_r)) return;
    float     travel = move_dir > 0.f ? 1.f : -1.f;
    float     y      = position().y + standing_origin_y;
    glm::vec2 here   = position();
    auto under = cast_ground(glm::vec2(here.x, y));
    auto ahead = cast_ground(glm::vec2(here.x + travel * climb_probe_dist, y));
    if (under && ahead)
        climb_angle_ahead = std::atan2(under->point.y - ahead->point.y, climb_probe_dist);   // y points down

    float reach = anim_state == AnimationState::Climbing ? climb_search_offset_x
                : anim_state == AnimationState::Running  ? run_step_ahead : swing_search_offset_x;
    if (auto goal = cast_ground(glm::vec2(here.x + travel * reach, y)))
        climb_goal_below = goal->point.y - here.y;
}

bool PlayerCharacter::at_step_boundary() const
{
    switch (anim_state) {
    case AnimationState::Standing:
        return true;
    case AnimationState::Walking:
    case AnimationState::Climbing:
        return gait_timer <= climb_switch_window;
    case AnimationState::Running:
        return run_phase == RunPhase::Drive && run_phase_time <= climb_switch_window && foot_pinned(stance_left);
    default:
        return false;
    }
}

LegPose PlayerCharacter::climb_stance_pose(float t) const
{
    float u   = glm::smoothstep(0.f, 1.f, t);
    float end = facing_dir * climb_stance_lean_angle;
    return { glm::mix(stance_phase_start.thigh, end, u), glm::mix(stance_phase_start.lower, end, u) };
}

LegPose PlayerCharacter::climb_swing_pose(bool swing_left, float t)
{
    glm::vec2 target = step_target(swing_left) + glm::vec2(0.f, ANKLE_RAISE);
    glm::vec2 hip    = hip_position(swing_left);

    float limit = (target.y - climb_clearance - hip.y) / THIGH_LEN;
    float thigh = climb_thigh_angle;
    while (thigh < climb_max_thigh_angle &&
           std::cos(thigh) + std::cos(thigh - climb_knee_bend) > limit)
        thigh = std::min(thigh + 0.05f, climb_max_thigh_angle);

    LegPose lifted { -facing_dir * thigh, -facing_dir * thigh + facing_dir * climb_knee_bend };
    if (t < climb_lift_end) {
        float u = glm::smoothstep(0.f, 1.f, t / std::max(climb_lift_end, 1e-3f));
        return { glm::mix(swing_phase_start.thigh, lifted.thigh, u),
                 glm::mix(swing_phase_start.lower, lifted.lower, u) };
    }
    LegPose placed = solve_leg_ik(hip, target, facing_dir);
    float   u      = glm::smoothstep(0.f, 1.f, (t - climb_lift_end) / std::max(1.f - climb_lift_end, 1e-3f));
    return { glm::mix(lifted.thigh, placed.thigh, u), glm::mix(lifted.lower, placed.lower, u) };
}

void PlayerCharacter::update_climbing(float dt)
{
    float period = std::max(walking ? climb_step_period : climb_run_step_period, 1e-3f);

    float cap = walking ? climb_max_speed : climb_run_max_speed;
    float vx  = com_velocity_x() - support_velocity().x;
    if (std::abs(vx) > cap)
        add_velocity_x(-std::copysign(std::min(std::abs(vx) - cap, climb_brake_decel * dt), vx));
    gait_timer = std::min(gait_timer + dt, period);
    float t = gait_timer / period;

    bool stance = stance_left;
    bool swing  = !stance;

    if (!foot_anchored(stance) && grounded(stance))
        anchor_foot(stance);

    if (!grounded(swing)) swing_lifted = true;
    if (grounded(swing) && t >= climb_lift_end && (swing_lifted || t >= 1.f)) {
        if (!foot_near_step_target(swing))
            step_target(swing) = pe->get_position(foot_id(swing));
        anchor_foot(swing);
        if (swing_lifted) last_step_left = swing;
        release_anchor(stance);
        stance_left  = swing;
        stance       = swing;
        swing        = !swing;
        gait_timer   = 0.f;
        t            = 0.f;
        swing_lifted = false;
        begin_gait_phase();
    }
    release_anchor(swing);

    float search_x = position().x + facing_dir * climb_search_offset_x;
    find_swing_foothold(swing, search_x, search_x - facing_dir * swing_search_back);

    leg_target(stance) = climb_stance_pose(t);
    leg_target(swing)  = climb_swing_pose(swing, t);
}

void PlayerCharacter::begin_run_cycle()
{
    bool stance = foot_anchored_l != foot_anchored_r ? foot_anchored_l : stance_left;
    stance_left = stance;
    if (!foot_anchored(stance) && grounded(stance))
        anchor_foot(stance);
    release_anchor(!stance);

    enter_run_phase(RunPhase::Drive);
    run_lead_in    = true;
    run_prev_vel_x = velocity().x - support_velocity().x;
}

// Running jump: carry on with the stride in the air, the push-off leg trailing and the other leading
void PlayerCharacter::begin_run_jump()
{
    stance_left    = squat_left;
    run_jump_air   = true;
    run_lead_in    = false;
    enter_run_phase(RunPhase::Flight);
    run_prev_vel_x = velocity().x - support_velocity().x;
}

// Anything other than carrying on running the way we face
bool PlayerCharacter::run_wants_change() const
{
    return move_dir * facing_dir <= 0.f || wants_turn() || walking;
}

void PlayerCharacter::begin_neutral_step()
{
    float vx          = velocity().x;
    neutral_travel    = std::abs(vx) > 1.f ? (vx > 0.f ? 1.f : -1.f) : facing_dir;
    neutral_x         = position().x + neutral_travel * neutral_step_offset;
    run_neutral_ready = false;
    run_lead_in       = false;
    enter_run_phase(RunPhase::Neutral);
}

void PlayerCharacter::update_neutral_step(float dt)
{
    bool stance = stance_left;
    bool swing  = !stance;

    float vx = com_velocity_x() - support_velocity().x;
    float dv = std::clamp(-vx, -neutral_brake_decel * dt, neutral_brake_decel * dt);
    add_velocity_x(dv);

    if (!run_neutral_ready) {
        bool found = scan_step_target(swing, neutral_x, neutral_x - neutral_travel * swing_search_back);
        if (found) {
            float dx   = std::abs(ankle_position(swing).x - step_target(swing).x);
            float lift = neutral_step_lift * std::clamp(dx / 2.f, 0.f, 1.f);
            leg_target(swing) = solve_leg_ik(hip_position(swing),
                                             step_target(swing) + glm::vec2(0.f, ANKLE_RAISE - lift), facing_dir);
        }
        leg_target(stance) = solve_leg_ik(hip_position(stance), ankle_position(stance), facing_dir);

        bool landed = found && grounded(swing) && run_phase_time > 0.1f;
        if (landed || !found || run_phase_time > 1.f) {
            if (landed) {
                anchor_foot(swing);
                last_step_left = swing;
                stance_left    = swing;
            }
            run_neutral_ready = true;
        }
        return;
    }

    for (bool left : { true, false })
        leg_target(left) = solve_leg_ik(hip_position(left), ankle_position(left), facing_dir);
}

void PlayerCharacter::enter_run_phase(RunPhase phase)
{
    run_phase      = phase;
    run_phase_time = 0.f;
}

// Direction the run cycle steps in: facing, except when braking after turning around mid-run,
// where the body is still sliding the old way
float PlayerCharacter::run_travel_dir() const
{
    return (run_stopping() && velocity().x * facing_dir < 0.f) ? -facing_dir : facing_dir;
}

// How far the hip has passed over the foot along dir
float PlayerCharacter::leg_over_foot_angle(bool left, float dir) const
{
    glm::vec2 foot = pe->get_position(foot_id(left));
    glm::vec2 hip  = hip_position(left);
    return std::atan2(dir * (hip.x - foot.x), foot.y - hip.y);
}

void PlayerCharacter::update_running(float dt)
{
    run_phase_time += dt;

    bool change = run_wants_change();
    if (run_phase == RunPhase::Neutral && run_neutral_ready && !change)
        begin_run_cycle();
    if (change && run_phase == RunPhase::Drive && foot_pinned(stance_left) && !run_jump_air)
        begin_neutral_step();
    if (run_phase == RunPhase::Neutral) {
        update_neutral_step(dt);
        return;
    }

    bool stance = stance_left;
    bool swing  = !stance;

    // Leave Drive once the leg is far enough behind or as soon as the anchor is lost (pin broke),
    if (run_phase == RunPhase::Drive && run_lead_in && foot_anchored(stance) &&
        leg_over_foot_angle(stance, run_travel_dir()) >= run_release_angle)
        enter_run_phase(RunPhase::Reach);
    if (!foot_anchored(stance)) run_lead_in = false;

    if (run_phase == RunPhase::Drive &&
        (!foot_anchored(stance) || leg_over_foot_angle(stance, run_travel_dir()) >= run_release_angle)) {
        bool pushed_off = foot_pinned(stance);
        release_anchor(stance);
        if (pushed_off)
            for (uint32_t id : limbs)
                if (id != INVALID && pe->world.bodies[id].inv_mass > 0.f) {
                    // Lift the body off the ground at push-off, for a bit of bounce in the run
                    float& vy = pe->world.bodies[id].velocity.y;
                    vy = std::min(vy, -run_lift_speed);
                }
        enter_run_phase(RunPhase::Flight);
    }
    if (run_phase == RunPhase::Flight && run_phase_time >= run_flight_delay)
        enter_run_phase(RunPhase::Reach);
    if (run_phase == RunPhase::Reach) {
        float search_x = position().x + run_travel_dir() * run_step_ahead * std::max(run_stop_scale(), 0.3f);
        find_swing_foothold(swing, search_x, search_x - run_travel_dir() * swing_search_back);
        if (foothold_too_low) aim_swing_ahead(swing, search_x);

        // Require real ground contact: anchoring a foot that's merely near its target lets
        // Drive run (and lift) while still airborne. On a running jump, not until we're coming down
        bool rising = run_jump_air && velocity().y < 0.f;
        if (grounded(swing) && !rising) {
            run_jump_air = false;
            if (!foot_near_step_target(swing))
                step_target(swing).x = pe->get_position(foot_id(swing)).x;
            anchor_foot(swing);
            last_step_left = swing;
            if (run_lead_in) {
                release_anchor(stance);
                run_lead_in = false;
            }
            stance_left = swing;
            stance      = swing;
            swing       = !swing;
            enter_run_phase(RunPhase::Drive);
        }
    }

    LegPose forward_tucked = { -facing_dir * run_swing_thigh_angle,
                               -facing_dir * run_swing_thigh_angle + facing_dir * run_tuck_knee_bend };
    float   back_thigh      = leg_angle(stance).thigh;
    LegPose trailing_tucked = { back_thigh, back_thigh + facing_dir * run_tuck_knee_bend };

    switch (run_phase) {
    case RunPhase::Drive: {
        glm::vec2 lead = glm::vec2(facing_dir * run_drive_lead, -run_drive_lift);
        if (run_stopping()) {
            float speed = std::max(std::abs(velocity().x) - run_stop_decel * dt, 0.f);
            lead = glm::vec2(run_travel_dir() * speed * dt, 0.f);
        }
        leg_target(stance) = solve_leg_ik(hip_position(stance) + lead, ankle_position(stance), facing_dir);
        leg_target(swing)  = forward_tucked;
        break;
    }
    case RunPhase::Flight:
        leg_target(swing)  = forward_tucked;
        leg_target(stance) = trailing_tucked;   
        break;
    case RunPhase::Reach: {
        leg_target(swing)  = reach_step_target(hip_position(swing), swing);
        leg_target(stance) = run_lead_in
            ? solve_leg_ik(hip_position(stance) + glm::vec2(facing_dir * run_drive_lead, 0.f),
                           ankle_position(stance), facing_dir)
            : trailing_tucked;
        break;
    }
    }

    run_speed_control(dt);
}

// 1 while running normally; while braking, shrinks with speed so strides shorten
float PlayerCharacter::run_stop_scale() const
{
    if (!run_stopping() || run_speed_target <= 0.f) return 1.f;
    return std::clamp(std::abs(velocity().x) / run_speed_target, 0.f, 1.f);
}

void PlayerCharacter::run_speed_control(float dt)
{
    if (dt <= 0.f) return;

    float mass = 0.f, vel_x = 0.f;
    for (uint32_t id : limbs) {
        if (id == INVALID) continue;
        const RigidBody& rb = pe->world.bodies[id];
        mass  += rb.mass;
        vel_x += rb.mass * rb.velocity.x;
    }
    if (mass <= 0.f) return;
    vel_x = vel_x / mass - support_velocity().x;

    // Derivative on velocity rather than error, so switching the target to 0 when stopping doesn't kick
    float target    = run_stopping() ? 0.f : facing_dir * run_speed_target;
    float error     = target - vel_x;
    float derror    = -(vel_x - run_prev_vel_x) / dt;
    run_prev_vel_x  = vel_x;

    float max_accel = run_stopping() ? run_stop_decel : run_lead_in ? run_lead_in_max_accel : run_max_accel;
    float accel     = std::clamp(run_speed_kp * error + run_speed_kd * derror, -max_accel, max_accel);
    float moved     = 0.f;
    for (uint32_t id : limbs)
        if (movable_limb(id)) {
            pe->world.bodies[id].velocity.x += accel * dt;
            moved += pe->world.bodies[id].mass;
        }
    push_supports(glm::vec2(moved * accel * dt, 0.f));
}

void PlayerCharacter::drive_legs(float dt)
{
    float torso_angle = rotation();
    bool  in_air      = anim_state == AnimationState::Jumping || anim_state == AnimationState::Airborne
                     || anim_state == AnimationState::Falling;
    bool  lead_in     = anim_state == AnimationState::Running && run_lead_in;
    bool  step_down   = anim_state == AnimationState::Walking && stepping_down;
    float speed       = in_air                                 ? air_leg_angle_speed
                      : lead_in                                ? max_leg_angle_speed * run_lead_in_speed_scale
                      : step_down                              ? max_leg_angle_speed
                      : anim_state == AnimationState::Climbing ? (walking ? climb_leg_angle_speed : climb_run_leg_angle_speed)
                      : anim_state != AnimationState::Walking ? max_leg_angle_speed
                      : running_backward()                     ? backward_run_leg_angle_speed
                                                               : walk_leg_angle_speed;
    float max_d       = speed * dt;

    for (bool left : { true, false }) {
        LegPose&       angle  = leg_angle(left);
        const LegPose& target = leg_target(left);
        if (anim_state == AnimationState::Standing && foot_pinned(left)) {
            ease_angle(angle.thigh, target.thigh, standing_leg_ease_rate, standing_leg_angle_speed, dt);
            ease_angle(angle.lower, target.lower, standing_leg_ease_rate, standing_leg_angle_speed, dt);
        } else {
            step_leg_angle(angle.thigh, target.thigh, max_d);
            step_leg_angle(angle.lower, target.lower, max_d);
        }

        // point toes when running, flatten before landing.
        float& foot = foot_angle(left);
        bool   running = anim_state == AnimationState::Running;
        if (foot_pinned(left)) {
            foot = wrap_angle(pe->world.bodies[foot_id(left)].position.z);
        } else {
            bool  reaching    = running && run_phase == RunPhase::Reach && left != stance_left;
            bool  trailing    = running && run_phase != RunPhase::Neutral && left == stance_left;
            bool  stepping    = (anim_state == AnimationState::Walking || anim_state == AnimationState::Climbing)
                             && left != stance_left;
            float point       = trailing ? run_trailing_foot_angle : run_foot_point_angle;
            float surface     = left ? step_target_angle_l : step_target_angle_r;
            float foot_target = (reaching || stepping) ? surface
                              : running              ? -facing_dir * point : 0.f;
            step_leg_angle(foot, foot_target, foot_angle_speed * dt);
        }

        animate_leg_fk(left ? Joint::HipL   : Joint::HipR,
                       left ? Joint::KneeL  : Joint::KneeR,
                       left ? Joint::AnkleL : Joint::AnkleR,
                       torso_angle, angle.thigh, angle.lower, foot);
    }
}

void PlayerCharacter::handle_jump(float dt)
{
    if (jump_timer < 0.f && !jump) jump_timer = std::min(jump_timer + dt, 0.f);

    if (jump_launched || anim_state == AnimationState::Jumping || run_jump_air) return;

    if (!grounded_l && !grounded_r && anim_state != AnimationState::Running) {
        will_jump      = false;
        jump_dir_timer = 0.0f;
        jump_timer     = 0.0f;
        return;
    }

    if (jump || will_jump) {
        jump_timer += dt;
        if (jump_timer >= 0.0f) jump_dir_timer += dt * move_dir;
    }
    if (!jump && jump_timer > 0.0f)       will_jump = true;
    if (jump_timer >= jump_max_charge_time) will_jump = true;

    if (anim_state == AnimationState::Running) {
        if (will_jump && jump_timer > 0.f && !any_foot_pinned() && air_time <= run_air_jump_window &&
            run_phase != RunPhase::Neutral)
            launch_run_stride_jump();
        return;
    }

    if (anim_state != AnimationState::JumpSquat) return;
    bool forced = false;
    if (squat_moving) {
        float travel = squat_vel_x >= 0.f ? 1.f : -1.f;
        bool  out_of_reach;
        if (travel * facing_dir > 0.f) {
            out_of_reach = leg_over_foot_angle(squat_left, travel) >= run_release_angle;
        } else {
            glm::vec2 ankle = ankle_position(squat_left);
            glm::vec2 want  = squat_hip_goal(dt);
            out_of_reach = glm::length(want - ankle) > THIGH_LEN + LOWER_LEN;
        }
        if (!foot_anchored(squat_left) || out_of_reach) {
            will_jump = true;
            forced    = true;
        }
    }
    if (will_jump && (forced || state_time >= jump_squat_time))
        launch_jump();
}

// Moving jump squat: the hip carries on at the entry speed while sinking toward the planted ankle
glm::vec2 PlayerCharacter::squat_hip_goal(float dt) const
{
    glm::vec2 ankle = ankle_position(squat_left);
    glm::vec2 want  = hip_position(squat_left) + glm::vec2(squat_vel_x * dt, jump_squat_sink_speed * dt);
    want.y = std::min(want.y, ankle.y - jump_squat_min_hip_height);
    return want;
}

// Mass-weighted horizontal velocity of the movable limbs
float PlayerCharacter::com_velocity_x() const
{
    float mass = 0.f, vel_x = 0.f;
    for (uint32_t id : limbs) {
        if (!movable_limb(id)) continue;
        mass  += pe->world.bodies[id].mass;
        vel_x += pe->world.bodies[id].mass * pe->world.bodies[id].velocity.x;
    }
    return mass > 0.f ? vel_x / mass : 0.f;
}

// Shift every movable limb's horizontal velocity by the same amount
void PlayerCharacter::add_velocity_x(float dv)
{
    for (uint32_t id : limbs)
        if (movable_limb(id))
            pe->world.bodies[id].velocity.x += dv;
}

void PlayerCharacter::launch_jump()
{
    float     charge  = std::clamp(jump_timer / std::max(jump_max_charge_time, 1e-3f), 0.f, 1.f);
    float     power   = FULL_JUMP_POWER * glm::mix(jump_min_power, 1.f, charge);
    glm::vec2 impulse = jump_impulse * glm::vec2(JUMP_RATIO.x * jump_dir_timer, -JUMP_RATIO.y * power);

    push_supports(impulse);
    release_anchor(true);
    release_anchor(false);

    float total_mass = 0.f;
    for (uint32_t id : limbs)
        if (id != INVALID) total_mass += pe->world.bodies[id].mass;
    if (total_mass > 0.f) {
        glm::vec2 dv = impulse / total_mass;
        for (uint32_t id : limbs)
            if (id != INVALID) pe->set_velocity(id, pe->get_velocity(id) + dv);
    }

    will_jump      = false;
    jump_timer     = -JUMP_DELAY;
    jump_dir_timer = 0.0f;
    jump_launched  = true;
}

// Jump from the middle of a running stride
void PlayerCharacter::launch_run_stride_jump()
{
    for (uint32_t id : limbs)
        if (movable_limb(id)) {
            float& vy = pe->world.bodies[id].velocity.y;
            vy = std::min(vy, 0.f);
        }
    launch_jump();
    jump_launched = false;
    squat_left    = stance_left;
    begin_run_jump();
}

void PlayerCharacter::update(float dt, bool apply_controls)
{
    ZoneScoped;
    if (!is_valid()) return;
    unpinned_time = (any_foot_pinned() || !(grounded_l || grounded_r)) ? 0.f : unpinned_time + dt;
    bool can_turn = anim_state == AnimationState::Running
                  ? run_phase == RunPhase::Neutral && run_neutral_ready
                  : !on_ground_gait() || can_transition();
    if (apply_controls && can_turn)
        update_facing();

    track_step_targets();

    grounded_l = foot_grounded(true);
    grounded_r = foot_grounded(false);
    air_time   = (grounded_l || grounded_r) ? 0.f : air_time + dt;

    if (apply_controls)
        handle_jump(dt);

    measure_climb_ahead();
    update_animation_state(dt);

    bool in_air = anim_state == AnimationState::Jumping || anim_state == AnimationState::Airborne
               || anim_state == AnimationState::Falling;
    fall_time   = (in_air && velocity().y >= 0.f) ? fall_time + dt : 0.f;   

    if (anim_state == AnimationState::Standing)
        update_standing_anchors();

    sync_foot_pin(true);
    sync_foot_pin(false);

    // While running, traction comes from pinning; a free foot with friction just snags on the ground.
    for (bool left : { true, false }) {
        bool slick = (anim_state == AnimationState::Running && !foot_pinned(left))
                  || anim_state == AnimationState::JumpSquat || anim_state == AnimationState::Jumping;
        pe->world.bodies[foot_id(left)].friction = slick ? 0.f : (left ? foot_friction_l : foot_friction_r);
    }

    float lean = 0.f;
    if (anim_state == AnimationState::Running) {
        float speed = std::clamp(velocity().x * facing_dir / std::max(run_speed_target, 1.f), 0.f, 1.f);
        lean = facing_dir * run_torso_lean_angle * speed;
    }
    ease_angle(torso_goal, lean, torso_upright_ease_rate, torso_upright_speed, dt);

    leg_target_l = leg_angle_l;
    leg_target_r = leg_angle_r;

    if (apply_controls)
        set_animation_goals(dt);

    drive_legs(dt);

    DebugDraw::get().point(left_step_target,  1.5f, 0x00FF00FF);   // green = left
    DebugDraw::get().point(right_step_target, 1.5f, 0xFF0000FF);   // red   = right

    animate_left_arm();
    animate_right_arm();
    apply_joint_goals();
}

void PlayerCharacter::draw_debug_ui() const
{
    static const char* STATE_NAMES[] = { "Standing", "Walking", "Running", "JumpSquat",
                                         "Jumping", "Airborne", "Falling", "Landing", "Climbing" };
    static const char* PHASE_NAMES[] = { "Drive", "Flight", "Reach", "Neutral" };
    auto name = [](const char* const* names, size_t n, uint32_t i) { return i < n ? names[i] : "?"; };
    auto yn   = [](bool b) { return b ? "yes" : "no"; };
    const ImVec4 WARN { 1.f, 0.6f, 0.2f, 1.f };

    AnimationState next = next_animation_state();
    ImGui::Text("State:  %s  (%.2fs)", name(STATE_NAMES, 9, (uint32_t)anim_state), state_time);
    if (next != anim_state)
        ImGui::TextColored(WARN, "Wants:  %s  (blocked: can_transition=%s, unpinned %.2fs)",
                           name(STATE_NAMES, 9, (uint32_t)next), yn(can_transition()), unpinned_time);
    else
        ImGui::Text("Wants:  (same)");

    ImGui::Text("Input: move %.0f (raw %.0f)  walk %s  jump %s  facing %+.0f  turn %s",
                move_dir, input_move_dir, yn(walking), yn(jump), facing_dir, yn(wants_turn()));
    ImGui::Text("Vel: (%.1f, %.1f)  air %.2fs  fall %.2fs", velocity().x, velocity().y, air_time, fall_time);

    if (anim_state == AnimationState::Running)
        ImGui::Text("Run: %s (%.2fs)  stance %s  lead-in %s  jump-air %s  neutral-ready %s  wants-change %s",
                    name(PHASE_NAMES, 4, (uint32_t)run_phase), run_phase_time, stance_left ? "L" : "R",
                    yn(run_lead_in), yn(run_jump_air), yn(run_neutral_ready), yn(run_wants_change()));
    if (anim_state == AnimationState::Walking)
        ImGui::Text("Walk: t %.2f  stance %s  dir %+.0f  commit %+.0f  lifted %s",
                    gait_timer, stance_left ? "L" : "R", gait_dir, step_commit_dir, yn(swing_lifted));
    if (step_history_count > 0) {
        size_t n = std::min<size_t>(step_history_count, STEP_HISTORY);
        float  t_min = 1e9f, t_max = 0.f, t_sum = 0.f, l_sum = 0.f;
        for (size_t i = 0; i < n; ++i) {
            t_min  = std::min(t_min, step_history_time[i]);
            t_max  = std::max(t_max, step_history_time[i]);
            t_sum += step_history_time[i];
            l_sum += step_history_length[i];
        }
        ImGui::Text("Last %zu steps: time %.3fs avg (spread %.3fs)  length %.1f avg",
                    n, t_sum / n, t_max - t_min, l_sum / n);
    }
    ImGui::Text("Climb: ahead %.0f deg (enter %.0f, exit %.0f)  goal %.1f below torso (max %.1f)  step boundary %s",
                glm::degrees(climb_angle_ahead), glm::degrees(climb_enter_angle), glm::degrees(climb_exit_angle),
                climb_goal_below, climb_goal_below_torso, yn(at_step_boundary()));
    if (anim_state == AnimationState::Climbing)
        ImGui::Text("Climbing: t %.2f (%s)  stance %s  lifted %s",
                    gait_timer / std::max(walking ? climb_step_period : climb_run_step_period, 1e-3f),
                    walking ? "walk" : "run", stance_left ? "L" : "R", yn(swing_lifted));
    if (anim_state == AnimationState::Walking || anim_state == AnimationState::Running ||
        anim_state == AnimationState::Climbing)
        ImGui::Text("Foothold: none %s  too-low %s  stepping-down %s  up %.2f  trail-lift %.2f",
                    yn(no_foothold), yn(foothold_too_low), yn(stepping_down), step_up_blend, trail_lift_blend);
    if (anim_state == AnimationState::JumpSquat || jump_timer != 0.f || will_jump)
        ImGui::Text("Jump: timer %.2f  will %s  squat moving %s on %s",
                    jump_timer, yn(will_jump), yn(squat_moving), squat_left ? "L" : "R");

    // Per foot: what the controller thinks vs what the physics says
    if (ImGui::BeginTable("feet", 7, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        for (const char* h : { "Foot", "Anchored", "Pinned", "Grounded", "Clearance", "On body", "Static" })
            ImGui::TableSetupColumn(h);
        ImGui::TableHeadersRow();
        for (bool left : { true, false }) {
            uint32_t id       = foot_id(left);
            bool     anchored = left ? foot_anchored_l : foot_anchored_r;
            bool     pinned   = left ? foot_pinned_l   : foot_pinned_r;
            bool     ground   = left ? grounded_l      : grounded_r;
            auto     gap      = sole_clearance(left, 8.f);
            JointId  pin      = left ? foot_pin_joint_l : foot_pin_joint_r;

            ImGui::TableNextRow();
            ImGui::TableNextColumn(); ImGui::Text("%s%s", left ? "L" : "R", left == stance_left ? " (stance)" : "");
            ImGui::TableNextColumn(); ImGui::Text("%s", yn(anchored));
            ImGui::TableNextColumn();
            if (anchored != pinned) ImGui::TextColored(WARN, "%s", yn(pinned));
            else                    ImGui::Text("%s", yn(pinned));
            ImGui::TableNextColumn(); ImGui::Text("%s", yn(ground));
            ImGui::TableNextColumn();
            if (gap) ImGui::Text("%.2f", *gap); else ImGui::Text("-");
            ImGui::TableNextColumn(); ImGui::Text("%s", pin ? "dynamic" : "-");
            ImGui::TableNextColumn(); ImGui::Text("%s", id != INVALID && pe->world.bodies[id].inv_mass <= 0.f ? "yes" : "no");
        }
        ImGui::EndTable();
    }
}

glm::vec2 PlayerCharacter::position() const { return pe->get_position(limbs[(size_t)Limb::Torso]); }
glm::vec2 PlayerCharacter::velocity() const { return pe->get_velocity(limbs[(size_t)Limb::Torso]); }
float     PlayerCharacter::rotation() const { return pe->get_rotation(limbs[(size_t)Limb::Torso]); }
