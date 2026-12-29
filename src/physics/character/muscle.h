#pragma once

#include <src/physics/physics.h>

#include <box2d/box2d.h>
#include <glm/glm.hpp>
#include <span>


float wrap_angle(float a);
float joint_angular_mass(b2BodyId a, b2BodyId b);
float chain_inertia(std::span<const Body> bodies, glm::vec2 pivot);

inline float max_stable_hertz(float dt, int substeps) { return 0.25f * float(substeps) / dt; }

inline float spring_lead(float rate, float hertz, float damping)
{
    return rate * 2.f * damping / (2.f * 3.14159265f * glm::max(hertz, 0.1f));
}

struct MuscleDef {
    Body      parent, child;
    glm::vec2 anchor_parent { 0.f }; 
    glm::vec2 anchor_child  { 0.f };

    bool  enable_limit { false };
    float lower_angle  { -1.f };    
    float upper_angle  {  1.f };
};

struct MuscleStrength {
    float hertz     { 10.f };    
    float damping   { 0.9f };   
    float max_accel { 2000.f };
};

class Muscle {
public:
    void create(b2WorldId world, const MuscleDef& def, std::span<const Body> chain = {});
    void destroy();
    bool valid() const { return b2Joint_IsValid(hinge) && b2Joint_IsValid(spring); }

    void set_target(float angle, float dt);
    void set_torque(float torque);

    void set_strength(const MuscleStrength& s) { strength = s; }
    void set_max_hertz(float hz)               { max_hertz = hz; }
    void set_chain_inertia(float inertia)      { chain = inertia; }

    float angle() const;         
    float target() const          { return target_angle; }
    float torque() const;       
    glm::vec2 pivot() const; // actual position of joint  

    float clamp_to_limits(float angle) const;

    Body parent_body() const { return parent; }
    Body child_body() const  { return child; }

private:
    b2JointId hinge  { b2_nullJointId };
    b2JointId spring { b2_nullJointId };
    Body      parent, child;
    glm::vec2 anchor_parent { 0.f };
    float     rest_offset   { 0.f }; 

    bool  enable_limit { false };
    float lower { 0.f }, upper { 0.f };

    MuscleStrength strength;
    float          max_hertz { 60.f };
    float          chain     { 0.f }; 

    float target_angle { 0.f };
    float target_rate  { 0.f };  
    bool  fresh        { true };

    float own_inertia() const { return joint_angular_mass(parent.id, child.id); }
    void  set_spring(float target, float hertz, float damping, float max_torque);
};
