#include "physics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <execution>
#include <tracy/Tracy.hpp>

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
    grid.at(pixel) = color.a >= PixelGrid::SOLID_ALPHA ? color : glm::vec4(0.f);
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

void Physics::init(float pixels_per_meter)
{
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
    any_removed = false;
}

void Physics::step(float dt)
{
    ZoneScoped;
    rebuild_dirty();
    flush_removed();
    b2World_SetGravity(world_id, to_b2(gravity));
    { ZoneScopedN("b2World_Step"); b2World_Step(world_id, dt, substeps); }
}

PixelBody* Physics::add_body(PixelGrid grid, const PixelBodyDesc& desc)
{
    auto pb  = std::make_unique<PixelBody>();
    pb->grid = std::move(grid);
    pb->grid.clear_faint();
    pb->desc = desc;
    pb->id   = ++last_id;

    b2BodyDef def = b2DefaultBodyDef();
    def.type      = desc.type;
    def.position  = to_pos(desc.position);
    def.rotation  = b2MakeRot(desc.angle);
    def.userData  = pb.get(); 
    pb->body.id   = b2CreateBody(world_id, &def);

    pb->list_index = pixel_bodies.size();
    PixelBody* raw = pb.get();
    pixel_bodies.push_back(std::move(pb));
    return raw;
}

Body Physics::create(PixelGrid grid, const PixelBodyDesc& desc)
{
    PixelBody* pb = add_body(std::move(grid), desc);
    pb->is_dirty = true;
    return pb->body;
}

Body Physics::create(const std::string& png_path, const PixelBodyDesc& desc)
{
    PixelGrid grid = PixelGrid::load(png_path);
    if (grid.pixels.empty()) return {};
    return create(std::move(grid), desc);
}

PixelBody* Physics::get(Body body) const
{
    if (!body.valid()) return nullptr;
    auto* pb = static_cast<PixelBody*>(b2Body_GetUserData(body.id));
    return pb && !pb->is_removed ? pb : nullptr;
}

void Physics::destroy(Body body)
{
    PixelBody* pb = get(body);
    if (!pb) return;
    pb->is_removed = true;
    any_removed    = true;
    b2Body_Disable(body.id);  
}

void Physics::flush_removed()
{
    if (!any_removed) return;
    ZoneScoped;
    for (size_t i = 0; i < pixel_bodies.size();) {
        if (!pixel_bodies[i]->is_removed) { i++; continue; }

        if (pixel_bodies[i]->body.valid()) b2DestroyBody(pixel_bodies[i]->body.id);

        // swap-remove: the last body moves into this slot
        if (i + 1 != pixel_bodies.size()) {
            pixel_bodies[i] = std::move(pixel_bodies.back());
            pixel_bodies[i]->list_index = i;
        }
        pixel_bodies.pop_back();
    }
    any_removed = false;
}

void Physics::rebuild_dirty()
{
    ZoneScoped;

    // create jobs
    jobs.clear();
    for (auto& pb : pixel_bodies)
        if (pb->is_dirty && !pb->is_removed) {
            pb->is_dirty = false;
            jobs.push_back({ pb.get() });
        }
    if (jobs.empty()) return;

    {
        ZoneScopedN("Compute rebuilds");
        if (parallel_rebuild && jobs.size() > 1)
            // parallelized rebuild
            std::for_each(std::execution::par, jobs.begin(), jobs.end(), [this](RebuildJob& job) { compute_rebuild(job); });
        else
            for (RebuildJob& job : jobs) compute_rebuild(job);
    }

    // apply to box2d
    {
        ZoneScopedN("Apply rebuilds");
        for (RebuildJob& job : jobs) apply_rebuild(job);
    }
}

Physics::ShapeData Physics::make_shape(const PixelGrid& grid, float density) const
{
    ShapeData s;
    s.polygons = generate_convex_shapes(grid, B2_MAX_POLYGON_VERTICES, simplify_epsilon);
    s.mass     = compute_mass(grid, density);
    return s;
}

void Physics::compute_rebuild(RebuildJob& job) const
{
    ZoneScoped;
    PixelBody& pb = *job.pb;

    std::vector<PixelIsland> islands = find_islands(pb.grid);
    if (islands.empty()) { job.empty = true; return; }

    // islands[0] (the largest) stays in this body; the rest become new bodies or are dropped
    for (size_t i = 1; i < islands.size(); i++) {
        const PixelIsland& island = islands[i];

        if (island.pixels.size() >= min_island_pixels) {
            Piece& piece       = job.pieces.emplace_back();
            piece.grid         = extract_island(pb.grid, island);
            piece.center_local = glm::vec2(island.min + island.max + 1) * 0.5f - pb.grid.half_size();
            piece.shape        = make_shape(piece.grid, pb.desc.density);
        }
        for (glm::ivec2 p : island.pixels) pb.grid.at(p) = glm::vec4(0.f);
    }

    job.shape = make_shape(pb.grid, pb.desc.density);
}

void Physics::apply_rebuild(RebuildJob& job)
{
    PixelBody& pb = *job.pb;

    if (job.empty) {
        destroy(pb.body);
        return;
    }

    // apply position and velocity of pieces
    for (Piece& piece : job.pieces) {
        PixelBodyDesc desc = pb.desc;
        desc.position = pb.body.world_point(piece.center_local);
        desc.angle    = pb.body.angle();

        PixelBody* split = add_body(std::move(piece.grid), desc);
        apply_shapes(*split, piece.shape);

        if (desc.type != b2_staticBody) {
            split->body.set_velocity(pb.body.velocity_at(split->body.center_of_mass()));
            split->body.set_angular_velocity(pb.body.angular_velocity());
        }
    }

    apply_shapes(pb, job.shape);
    pb.revision++;
}

void Physics::apply_shapes(PixelBody& pb, const ShapeData& shape)
{
    b2BodyId id = pb.body.id;

    shape_scratch.resize(size_t(b2Body_GetShapeCount(id)));
    b2Body_GetShapes(id, shape_scratch.data(), int(shape_scratch.size()));
    for (b2ShapeId s : shape_scratch) b2DestroyShape(s, false);

    b2ShapeDef def = b2DefaultShapeDef();
    def.material.friction   = pb.desc.friction;
    def.filter.categoryBits = pb.desc.category;
    def.filter.maskBits     = pb.desc.mask;
    def.updateBodyMass      = false; 

    for (const Polygon& piece : shape.polygons) {
        std::array<b2Vec2, B2_MAX_POLYGON_VERTICES> verts;
        int count = std::min(int(piece.size()), B2_MAX_POLYGON_VERTICES);
        for (int k = 0; k < count; k++) verts[k] = to_b2(piece[k]);
        b2Hull hull = b2ComputeHull(verts.data(), count);
        if (hull.count < 3) continue;   // degenerate sliver
        b2Polygon poly = b2MakePolygon(&hull, 0.f);
        b2CreatePolygonShape(id, &def, &poly);
    }

    if (pb.desc.type == b2_dynamicBody)
        b2Body_SetMassData(id, { shape.mass.mass, to_b2(shape.mass.center), shape.mass.inertia });
}

Body Physics::body_at(glm::vec2 world) const
{
    struct Query { const Physics* physics; glm::vec2 point; Body found; } q { this, world, {} };

    auto callback = [](b2ShapeId shape, void* ctx) -> bool {
        auto*      q  = static_cast<Query*>(ctx);
        Body       b  { b2Shape_GetBody(shape) };
        PixelBody* pb = q->physics->get(b);
        if (pb && pb->solid_at(q->point)) { q->found = b; return false; } 
        return true;
    };
    b2AABB box { to_b2(world - 0.5f), to_b2(world + 0.5f) };
    b2World_OverlapAABB(world_id, b2Pos_zero, box, b2DefaultQueryFilter(), callback, &q);
    return q.found;
}

int Physics::erase_circle(glm::vec2 world_center, float radius, bool include_static)
{
    struct Query { const Physics* physics; std::vector<PixelBody*> touched; } q { this, {} };
    auto callback = [](b2ShapeId shape, void* ctx) -> bool {
        auto*      q  = static_cast<Query*>(ctx);
        PixelBody* pb = q->physics->get(Body { b2Shape_GetBody(shape) });
        if (pb && std::find(q->touched.begin(), q->touched.end(), pb) == q->touched.end()) q->touched.push_back(pb);
        return true;
    };
    b2AABB box { to_b2(world_center - radius), to_b2(world_center + radius) };
    b2World_OverlapAABB(world_id, b2Pos_zero, box, b2DefaultQueryFilter(), callback, &q);

    int removed = 0;
    for (PixelBody* pb : q.touched)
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

    return RaycastHit { Body { b2Shape_GetBody(r.shapeId) }, from_pos(r.point), to_glm(r.normal), r.fraction * max_distance };
}
