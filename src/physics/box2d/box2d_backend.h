#pragma once

#include "../physics_backend.h"
#include "../joint.h"
#include <box2d/box2d.h>
#include <glm/glm.hpp>
#include <cstdint>
#include <vector>

struct RigidBody;

class Box2DBackend : public PhysicsBackend {
public:
    static constexpr float PIXELS_PER_METER = 20.f;

    int substeps { 10 };

    Box2DBackend();
    ~Box2DBackend() override;

    void step(PhysicsWorld& world, float dt) override;
    void reset() override;

    void bodies_in_box(const PhysicsWorld& world, glm::vec2 min, glm::vec2 max, std::vector<uint32_t>& out) const;

private:
    struct BodyEntry {
        b2BodyId   id         { b2_nullBodyId };
        uint32_t   generation { 0 };
        b2BodyType type       { b2_staticBody };
        // Last state exchanged with Box2D, used to detect edits made by gameplay code
        glm::vec3  position   {};
        glm::vec3  velocity   {};
        std::vector<glm::vec2> shape;
        float      mass       { 0.f };
        float      inertia    { 0.f };
        float      friction   { 0.f };
        uint32_t   layer      { 0 };
        uint32_t   mask       { 0 };
    };

    struct JointEntry {
        b2JointId id         { b2_nullJointId };
        uint32_t  generation { 0 };
        JointDef  def;   
        float     tuned_hertz { 0.f };
        float     target_rate { 0.f };
    };

    b2WorldId world_id  { b2_nullWorldId };
    b2BodyId  ground_id { b2_nullBodyId };  

    std::vector<BodyEntry>     bodies;  
    std::vector<JointEntry>    joints;  
    std::vector<b2ShapeId>     shape_scratch;
    std::vector<b2ContactData> contact_scratch;
    float                      joint_hertz      { 0.f };   
    float                      max_spring_hertz { 0.f };
    float                      step_dt          { 1.f / 60.f };

    void destroy_body(BodyEntry& e);
    void build_shapes(BodyEntry& e, const RigidBody& rb);
    void sync_bodies(PhysicsWorld& world);
    void sync_joints(PhysicsWorld& world);
    void create_joint(JointEntry& e, const JointDef& def);
    void update_joint(JointEntry& e, const JointDef& def);
    void read_back(PhysicsWorld& world, float dt);
};
