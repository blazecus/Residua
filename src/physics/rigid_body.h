#pragma once

#include "../physics/body_image.h"
#include "../physics/shape_gen.h"
#include <glm/glm.hpp>
#include <cstdint>
#include <vector>

struct RigidBody {
    LoadedBodyImage sprite;
    std::vector<glm::vec2> shape;

    glm::vec3 position{0.f};
    glm::vec3 velocity{0.f};

    glm::vec2 com_local{0.f};  

    float    density{1.f};
    float    mass{1.f};
    float    inertia{1.f};
    float    inv_mass{1.f};
    float    inv_inertia{1.f};
    float    friction{0.3f};
    float    angular_damping{1.f};
    float    fracture_threshold{0.f};  // |normal lambda| needed to fracture; 0 = unbreakable

    uint32_t collision_layer{0x00000001u};
    uint32_t collision_mask {0xFFFFFFFFu};

    glm::vec2 ext_force {0.f};
    float     ext_torque{0.f};

    bool     visible   {true};
    bool     flip_h    {false};
    uint32_t draw_layer{0};

    // Bodies connected by joints (they don't collide). Maintained by PhysicsWorld
    std::vector<uint32_t> joint_connected;

    void generate_shape();

    void compute_mass_properties(float density = 1.f);
};
