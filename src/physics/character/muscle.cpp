#include "muscle.h"

#include <algorithm>
#include <cmath>

static constexpr float PI  = 3.14159265f;
static constexpr float TAU = 2.f * PI;

float wrap_angle(float a)
{
    return std::atan2(std::sin(a), std::cos(a));
}

float joint_angular_mass(b2BodyId a, b2BodyId b)
{
    auto inv_inertia = [](b2BodyId id) {
        if (!b2Body_IsValid(id) || b2Body_GetType(id) != b2_dynamicBody) return 0.f;
        float i = b2Body_GetRotationalInertia(id);
        return i > 0.f ? 1.f / i : 0.f;
    };
    float inv = inv_inertia(a) + inv_inertia(b);
    return inv > 1e-8f ? 1.f / inv : 0.f;
}

float chain_inertia(std::span<const Body> bodies, glm::vec2 pivot)
{
    float total = 0.f;
    for (const Body& b : bodies) {
        if (!b.valid()) continue;
        glm::vec2 r = b.center_of_mass() - pivot;
        total += b2Body_GetRotationalInertia(b.id) + b2Body_GetMass(b.id) * glm::dot(r, r);
    }
    return total;
}

void Muscle::create(b2WorldId world, const MuscleDef& def, std::span<const Body> chain_bodies)
{
    destroy();
    parent        = def.parent;
    child         = def.child;
    anchor_parent = def.anchor_parent;
    enable_limit  = def.enable_limit;
    lower         = std::max(def.lower_angle, -0.99f * PI);
    upper         = std::min(def.upper_angle,  0.99f * PI);

    float rest = wrap_angle(child.angle() - parent.angle());

    b2RevoluteJointDef h = b2DefaultRevoluteJointDef();
    h.base.bodyIdA     = parent.id;
    h.base.bodyIdB     = child.id;
    h.base.localFrameA = { to_b2(def.anchor_parent), b2MakeRot(rest) };
    h.base.localFrameB = { to_b2(def.anchor_child),  b2Rot_identity };
    h.enableLimit      = enable_limit;
    h.lowerAngle       = lower;
    h.upperAngle       = upper;
    hinge = b2CreateRevoluteJoint(world, &h);

    b2MotorJointDef s = b2DefaultMotorJointDef();
    s.base.bodyIdA      = parent.id;
    s.base.bodyIdB      = child.id;
    s.base.localFrameA  = { to_b2(def.anchor_parent), b2MakeRot(rest) };
    s.base.localFrameB  = { to_b2(def.anchor_child),  b2Rot_identity };
    s.linearHertz       = 0.f;
    s.maxSpringForce    = 0.f;
    s.maxVelocityForce  = 0.f;
    s.maxVelocityTorque = 0.f;
    s.angularHertz      = 0.f;
    s.maxSpringTorque   = 0.f;
    spring = b2CreateMotorJoint(world, &s);

    rest_offset = rest;

    if (chain_bodies.empty()) { Body c[] = { child }; chain = chain_inertia(c, pivot()); }
    else                      chain = chain_inertia(chain_bodies, pivot());

    target_angle = 0.f;
    target_rate  = 0.f;
    fresh        = true;
}

void Muscle::destroy()
{
    if (b2Joint_IsValid(spring)) b2DestroyJoint(spring);
    if (b2Joint_IsValid(hinge))  b2DestroyJoint(hinge);
    spring = hinge = b2_nullJointId;
}

float Muscle::angle() const
{
    return b2Joint_IsValid(hinge) ? b2RevoluteJoint_GetCurrentAngle(hinge) : 0.f;
}

float Muscle::torque() const
{
    return b2Joint_IsValid(spring) ? b2Joint_GetConstraintTorque(spring) : 0.f;
}

glm::vec2 Muscle::pivot() const
{
    return parent.world_point(anchor_parent);
}

float Muscle::clamp_to_limits(float a) const
{
    a = wrap_angle(a);
    return enable_limit ? std::clamp(a, lower, upper) : a;
}

void Muscle::set_spring(float target, float hertz, float damping, float max_torque)
{
    if (!valid()) return;
    b2Joint_SetLocalFrameA(spring, { to_b2(anchor_parent), b2MakeRot(rest_offset + target) });
    b2MotorJoint_SetAngularHertz(spring, hertz);
    b2MotorJoint_SetAngularDampingRatio(spring, damping);
    b2MotorJoint_SetMaxSpringTorque(spring, max_torque);
    b2Joint_WakeBodies(spring);
}

void Muscle::set_target(float angle, float dt)
{
    float target = clamp_to_limits(angle);

    float rate = (fresh || dt <= 0.f) ? 0.f : wrap_angle(target - target_angle) / dt;
    target_rate += 0.4f * (std::clamp(rate, -30.f, 30.f) - target_rate);
    target_angle = target;
    fresh        = false;

    float own   = own_inertia();
    float ratio = own > 0.f ? std::sqrt(std::max(chain / own, 1.f)) : 1.f;
    float hertz = std::min(strength.hertz * ratio, max_hertz);

    float lead = std::clamp(spring_lead(target_rate, strength.hertz, strength.damping), -0.4f, 0.4f);
    set_spring(clamp_to_limits(target + lead), hertz, strength.damping * ratio,
               strength.max_accel * std::max(chain, own));
}

void Muscle::set_torque(float torque)
{
    constexpr float WIND = 1.2f;
    float inertia = std::max(own_inertia(), 1e-3f);
    float hertz   = std::sqrt(std::abs(torque) / WIND / inertia) / TAU;
    float now     = angle();

    set_spring(now + (torque >= 0.f ? WIND : -WIND), std::clamp(hertz, 1.f, max_hertz), 0.05f,
               std::max(2.f * std::abs(torque), 1.f));

    target_angle = now;
    fresh        = true;
}
