#pragma once

#include <glm/glm.hpp>
#include <cstdint>
#include <limits>

enum class JointType : uint8_t {
    Revolute,     
    Weld,       
    AngleSpring, 
    Target,      
    Distance,    
    Muscle,      
};

struct JointDef {
    JointType type   { JointType::Revolute };
    uint32_t  body_a { ~0u };
    uint32_t  body_b { ~0u };
    glm::vec2 anchor_a {};  
    glm::vec2 anchor_b {};

    float     target_angle { 0.f };
    glm::vec2 target       {};  
    float     rest_length  { 0.f }; 

    float hertz         { 0.f };
    float damping_ratio { 0.f };
    float max_force     { std::numeric_limits<float>::infinity() };  
    bool angular_reaction { true };
    bool servo { false };

    bool  enable_limit { false };
    float limit_min    { 0.f };
    float limit_max    { 0.f };
    float limit_center { 0.f };  

    bool world_anchored() const { return type == JointType::AngleSpring || type == JointType::Target; }
};

struct JointId {
    uint32_t index      { ~0u };
    uint32_t generation { 0 };

    explicit operator bool() const { return index != ~0u; }
    bool operator==(const JointId&) const = default;
};

static constexpr JointId INVALID_JOINT {};
