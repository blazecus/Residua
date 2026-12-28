#include "physics.h"
#include "shape_gen.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <tracy/Tracy.hpp>

// ── PixelBody ─────────────────────────────────────────────────────────────────

glm::ivec2 PixelBody::world_to_pixel(glm::vec2 world) const
{
    glm::vec2 grid_pos = body.local_point(world) + grid.half_size();
    return glm::ivec2(glm::floor(grid_pos));
}

glm::vec2 PixelBody::pixel_to_world(glm::ivec2 pixel) const
{
    return body.world_point(grid.local_center(pixel));
}

void PixelBody::set_pixel(glm::ivec2 pixel, glm::vec4 color)
{
    if (!grid.in_bounds(pixel)) return;
    grid.at(pixel) = color;
    is_dirty = true;
}

int PixelBody::erase_circle(glm::vec2 world_center, float radius)
{
    // walk the grid cells covering the circle's bounding box, in body-local space
    glm::vec2  c   = body.local_point(world_center) + grid.half_size();
    glm::ivec2 min = glm::max(glm::ivec2(glm::floor(c - radius)), glm::ivec2(0));
    glm::ivec2 max = glm::min(glm::ivec2(glm::floor(c + radius)), glm::ivec2(int(grid.width) - 1, int(grid.height) - 1));

    int removed = 0;
    for (int y = min.y; y <= max.y; y++)
        for (int x = min.x; x <= max.x; x++) {
            glm::vec2 d = glm::vec2(x, y) + 0.5f - c;
            if (glm::dot(d, d) > radius * radius) continue;
            glm::vec4& p = grid.at({ x, y });
            if (p.a <= 0.f) continue;
            p = glm::vec4(0.f);
            removed++;
        }
    if (removed) is_dirty = true;
    return removed;
}

void Physics::init(SpriteRenderer& sprite_renderer, float pixels_per_meter)
{
    sprites = &sprite_renderer;

    b2SetLengthUnitsPerMeter(pixels_per_meter);

    b2WorldDef def = b2DefaultWorldDef();
    def.gravity    = to_b2(gravity);
    world_id = b2CreateWorld(&def);
}

void Physics::cleanup()
{
    clear();
    if (b2World_IsValid(world_id)) b2DestroyWorld(world_id);
    world_id = b2_nullWorldId;
}

void Physics::clear()
{
    for (auto& pb : pixel_bodies)
        if (pb->body.valid()) b2DestroyBody(pb->body.id);
    pixel_bodies.clear();
}

void Physics::step(float dt)
{
    ZoneScoped;
    rebuild_dirty();
    b2World_SetGravity(world_id, to_b2(gravity));
    { ZoneScopedN("b2World_Step"); b2World_Step(world_id, dt, substeps); }
}

PixelBody* Physics::create(PixelGrid grid, const PixelBodyDesc& desc)
{
    auto pb  = std::make_unique<PixelBody>();
    pb->grid = std::move(grid);
    pb->desc = desc;

    b2BodyDef def = b2DefaultBodyDef();
    def.type      = desc.type;
    def.position  = to_pos(desc.position);
    def.rotation  = b2MakeRot(desc.angle);
    def.userData  = pb.get();
    pb->body.id   = b2CreateBody(world_id, &def);

    pb->sprite = sprites->create(pb->grid.width, pb->grid.height, pb->grid.pixels.data());

    // initially split every island
    pb->is_dirty = true;
    PixelBody* raw = pb.get();
    pixel_bodies.push_back(std::move(pb));
    return raw;
}

PixelBody* Physics::create(const std::string& png_path, const PixelBodyDesc& desc)
{
    PixelGrid grid = PixelGrid::load(png_path);
    if (grid.pixels.empty()) return nullptr;
    return create(std::move(grid), desc);
}

void Physics::destroy(PixelBody* body)
{
    auto it = std::find_if(pixel_bodies.begin(), pixel_bodies.end(),
                           [&](const auto& pb) { return pb.get() == body; });
    if (it == pixel_bodies.end()) return;
    if ((*it)->body.valid()) b2DestroyBody((*it)->body.id);
    pixel_bodies.erase(it);
}

void Physics::rebuild_dirty()
{
    ZoneScoped;
    for (size_t i = 0; i < pixel_bodies.size(); i++)
        if (pixel_bodies[i]->is_dirty) rebuild(*pixel_bodies[i]);
    remove_dead();
}

void Physics::rebuild(PixelBody& pb)
{
    pb.is_dirty = false;

    std::vector<PixelIsland> islands = find_islands(pb.grid);

    // nothing solid left: the body goes away 
    if (islands.empty()) {
        b2DestroyBody(pb.body.id);
        pb.body.id = b2_nullBodyId;
        return;
    }

    // islands[0] (the largest) stays in this body; the rest become new bodies or are dropped
    for (size_t i = 1; i < islands.size(); i++) {
        const PixelIsland& island = islands[i];

        if (island.pixels.size() >= min_island_pixels) {
            PixelGrid piece = extract_island(pb.grid, island);

            // place the piece where its pixels already are in the world
            glm::vec2 piece_center_grid = glm::vec2(island.min + island.max + 1) * 0.5f;
            PixelBodyDesc desc = pb.desc;
            desc.position = pb.body.world_point(piece_center_grid - pb.grid.half_size());
            desc.angle    = pb.body.angle();

            PixelBody* split = create(std::move(piece), desc);
            build_shapes(*split);
            split->is_dirty = false;

            // keep the motion it had as part of the parent
            if (desc.type != b2_staticBody) {
                split->body.set_velocity(pb.body.velocity_at(split->body.center_of_mass()));
                split->body.set_angular_velocity(pb.body.angular_velocity());
            }
        }

        for (glm::ivec2 p : island.pixels) pb.grid.at(p) = glm::vec4(0.f);
    }

    build_shapes(pb);
    sprites->update(pb.sprite, pb.grid.pixels.data());
}

void Physics::build_shapes(PixelBody& pb)
{
    ZoneScoped;
    b2BodyId id = pb.body.id;

    shape_scratch.resize(size_t(b2Body_GetShapeCount(id)));
    b2Body_GetShapes(id, shape_scratch.data(), int(shape_scratch.size()));
    for (b2ShapeId s : shape_scratch) b2DestroyShape(s, false);

    b2ShapeDef def = b2DefaultShapeDef();
    def.material.friction   = pb.desc.friction;
    def.filter.categoryBits = pb.desc.category;
    def.filter.maskBits     = pb.desc.mask;
    def.updateBodyMass      = false;   // mass comes from the pixels, below

    for (const Polygon& piece : generate_convex_shapes(pb.grid, B2_MAX_POLYGON_VERTICES, simplify_epsilon)) {
        std::array<b2Vec2, B2_MAX_POLYGON_VERTICES> verts;
        int count = std::min(int(piece.size()), B2_MAX_POLYGON_VERTICES);
        for (int k = 0; k < count; k++) verts[k] = to_b2(piece[k]);
        b2Hull hull = b2ComputeHull(verts.data(), count);
        if (hull.count < 3) continue;   // degenerate sliver
        b2Polygon poly = b2MakePolygon(&hull, 0.f);
        b2CreatePolygonShape(id, &def, &poly);
    }

    // mass from the solid pixels
    if (pb.desc.type == b2_dynamicBody) {
        PixelMass m = compute_mass(pb.grid, pb.desc.density);
        b2Body_SetMassData(id, { m.mass, to_b2(m.center), m.inertia });
    }
}

void Physics::remove_dead()
{
    std::erase_if(pixel_bodies, [](const auto& pb) { return !pb->body.valid(); });
}

PixelBody* Physics::body_at(glm::vec2 world)
{
    struct Query { glm::vec2 point; PixelBody* found; } q { world, nullptr };

    auto callback = [](b2ShapeId shape, void* ctx) -> bool {
        auto* q  = static_cast<Query*>(ctx);
        auto* pb = static_cast<PixelBody*>(b2Body_GetUserData(b2Shape_GetBody(shape)));
        if (pb && pb->solid_at(q->point)) { q->found = pb; return false; }   // stop
        return true;
    };
    b2AABB box { to_b2(world - 0.5f), to_b2(world + 0.5f) };
    b2World_OverlapAABB(world_id, b2Pos_zero, box, b2DefaultQueryFilter(), callback, &q);
    return q.found;
}

int Physics::erase_circle(glm::vec2 world_center, float radius, bool include_static)
{
    std::vector<PixelBody*> touched;
    auto callback = [](b2ShapeId shape, void* ctx) -> bool {
        auto* pb = static_cast<PixelBody*>(b2Body_GetUserData(b2Shape_GetBody(shape)));
        auto* list = static_cast<std::vector<PixelBody*>*>(ctx);
        if (pb && std::find(list->begin(), list->end(), pb) == list->end()) list->push_back(pb);
        return true;
    };
    b2AABB box { to_b2(world_center - radius), to_b2(world_center + radius) };
    b2World_OverlapAABB(world_id, b2Pos_zero, box, b2DefaultQueryFilter(), callback, &touched);

    int removed = 0;
    for (PixelBody* pb : touched)
        if (include_static || pb->desc.type != b2_staticBody)
            removed += pb->erase_circle(world_center, radius);
    return removed;
}

std::optional<RaycastHit> Physics::raycast(glm::vec2 origin, glm::vec2 direction, float max_distance, uint64_t mask) const
{
    float len = glm::length(direction);
    if (len <= 0.f) return std::nullopt;
    glm::vec2 translation = direction / len * max_distance;

    b2QueryFilter filter = b2DefaultQueryFilter();
    filter.maskBits      = mask;
    b2RayResult r = b2World_CastRayClosest(world_id, to_pos(origin), to_b2(translation), filter);
    if (!r.hit) return std::nullopt;

    auto* pb = static_cast<PixelBody*>(b2Body_GetUserData(b2Shape_GetBody(r.shapeId)));
    return RaycastHit { pb, from_pos(r.point), to_glm(r.normal), r.fraction * max_distance };
}

void Physics::draw(SpriteRenderer& sprite_renderer) const
{
    for (const auto& pb : pixel_bodies)
        sprite_renderer.draw(pb->sprite, pb->body.position(), pb->body.angle(), pb->desc.layer);
}
