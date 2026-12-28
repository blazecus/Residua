#pragma once

#include "pixel_grid.h"
#include <src/renderer/sprite_renderer.h>

#include <box2d/box2d.h>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// convert box2d types
inline b2Vec2    to_b2(glm::vec2 v)  { return { v.x, v.y }; }
inline glm::vec2 to_glm(b2Vec2 v)    { return { v.x, v.y }; }
inline b2Pos     to_pos(glm::vec2 v) { return b2ToPos(to_b2(v)); }
inline glm::vec2 from_pos(b2Pos p)   { return to_glm(b2SubPos(p, b2Pos_zero)); }

// handle to a Box2D body
struct Body {
    b2BodyId id { b2_nullBodyId };

    bool valid() const { return b2Body_IsValid(id); }

    glm::vec2 position() const          { return from_pos(b2Body_GetPosition(id)); }  
    float     angle() const             { return b2Rot_GetAngle(b2Body_GetRotation(id)); }
    glm::vec2 center_of_mass() const    { return from_pos(b2Body_GetWorldCenter(id)); }
    glm::vec2 velocity() const          { return to_glm(b2Body_GetLinearVelocity(id)); } 
    float     angular_velocity() const  { return b2Body_GetAngularVelocity(id); }
    glm::vec2 velocity_at(glm::vec2 world) const { return to_glm(b2Body_GetWorldPointVelocity(id, to_pos(world))); }

    glm::vec2 world_point(glm::vec2 local) const { return from_pos(b2Body_GetWorldPoint(id, to_b2(local))); }
    glm::vec2 local_point(glm::vec2 world) const { return to_glm(b2Body_GetLocalPoint(id, to_pos(world))); }

    void set_transform(glm::vec2 position, float angle) { b2Body_SetTransform(id, to_pos(position), b2MakeRot(angle)); }
    void set_velocity(glm::vec2 v)                      { b2Body_SetLinearVelocity(id, to_b2(v)); }
    void set_angular_velocity(float w)                  { b2Body_SetAngularVelocity(id, w); }

    void apply_force(glm::vec2 f)                       { b2Body_ApplyForceToCenter(id, to_b2(f), true); }
    void apply_force_at(glm::vec2 f, glm::vec2 world)   { b2Body_ApplyForce(id, to_b2(f), to_pos(world), true); }
    void apply_impulse_at(glm::vec2 j, glm::vec2 world) { b2Body_ApplyLinearImpulse(id, to_b2(j), to_pos(world), true); }
    void apply_torque(float t)                          { b2Body_ApplyTorque(id, t, true); }
};

struct PixelBodyDesc {
    b2BodyType type     { b2_dynamicBody };
    glm::vec2  position { 0.f };  
    float      angle    { 0.f };
    float      density  { 1.f }; 
    float      friction { 0.6f };
    uint64_t   category { 0x1 };
    uint64_t   mask     { ~0ull };
    int        layer    { 1 }; 
};

class Physics;

class PixelBody {
public:
    Body          body;
    PixelGrid     grid;
    SpriteId      sprite;
    PixelBodyDesc desc;

    glm::ivec2 world_to_pixel(glm::vec2 world) const;
    glm::vec2  pixel_to_world(glm::ivec2 pixel) const;

    bool solid_at(glm::vec2 world) const { return grid.solid(world_to_pixel(world)); }

    void set_pixel(glm::ivec2 pixel, glm::vec4 color);
    int  erase_circle(glm::vec2 world_center, float radius);  

    bool dirty() const { return is_dirty; }
    void mark_dirty()  { is_dirty = true; }

private:
    friend class Physics;
    bool is_dirty { false };
};

struct RaycastHit {
    PixelBody* body;   
    glm::vec2  point;
    glm::vec2  normal;
    float      distance;
};

class Physics {
public:
    glm::vec2 gravity   { 0.f, 9.8f * 20.f }; 
    int       substeps  { 4 };
    uint32_t  min_island_pixels { 2 };
    float     simplify_epsilon  { 0.5f };

    void init(SpriteRenderer& sprites, float pixels_per_meter = 20.f);
    void cleanup();

    void step(float dt);

    PixelBody* create(PixelGrid grid, const PixelBodyDesc& desc);
    PixelBody* create(const std::string& png_path, const PixelBodyDesc& desc);
    // Destroys immediately: pointers to this body become invalid
    void       destroy(PixelBody* body);
    void       clear();

    void rebuild_dirty();

    PixelBody* body_at(glm::vec2 world);
    int        erase_circle(glm::vec2 world_center, float radius, bool include_static = true);

    std::optional<RaycastHit> raycast(glm::vec2 origin, glm::vec2 direction, float max_distance,
                                      uint64_t mask = ~0ull) const;

    void draw(SpriteRenderer& sprites) const;

    const std::vector<std::unique_ptr<PixelBody>>& bodies() const { return pixel_bodies; }
    b2WorldId world() const { return world_id; }

private:
    b2WorldId       world_id { b2_nullWorldId };
    SpriteRenderer* sprites  { nullptr };

    std::vector<std::unique_ptr<PixelBody>> pixel_bodies;
    std::vector<b2ShapeId>                  shape_scratch;

    void rebuild(PixelBody& pb);
    void build_shapes(PixelBody& pb);
    void remove_dead();
};
