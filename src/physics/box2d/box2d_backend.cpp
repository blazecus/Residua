#include "box2d_backend.h"
#include "../physics_world.h"
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <limits>
#include <numeric>
#include <tracy/Tracy.hpp>

namespace {

b2Vec2 to_b2(glm::vec2 v) { return { v.x, v.y }; }

b2Transform make_frame(glm::vec2 p, float angle = 0.f) { return { to_b2(p), b2MakeRot(angle) }; }

float wrap_angle(float a) { return std::atan2(std::sin(a), std::cos(a)); }

float cross2(glm::vec2 a, glm::vec2 b) { return a.x * b.y - a.y * b.x; }

// convert a shape into a box2d-compatible shape (concave -> multiple convex shapes)
// B2_MAX_POLYGON_VERTICES limits our vertex count
std::vector<std::vector<glm::vec2>> convex_decompose(const std::vector<glm::vec2>& outline)
{
    // Duplicate and collinear points make degenerate ears
    std::vector<glm::vec2> pts;
    for (glm::vec2 v : outline)
        if (pts.empty() || glm::distance(pts.back(), v) > 1e-4f) pts.push_back(v);
    while (pts.size() > 1 && glm::distance(pts.front(), pts.back()) <= 1e-4f) pts.pop_back();
    for (bool removed = true; removed;) {
        removed = false;
        for (size_t i = 0; i < pts.size() && pts.size() > 3;) {
            size_t    n = pts.size();
            glm::vec2 a = pts[(i + n - 1) % n], b = pts[i], c = pts[(i + 1) % n];
            if (std::abs(cross2(b - a, c - b)) < 1e-5f) { pts.erase(pts.begin() + i); removed = true; }
            else i++;
        }
    }
    if (pts.size() < 3) return {};

    float area = 0.f;
    for (size_t i = 0; i < pts.size(); i++) area += cross2(pts[i], pts[(i + 1) % pts.size()]);
    if (area < 0.f) std::reverse(pts.begin(), pts.end());

    auto turn = [&](int a, int b, int c) { return cross2(pts[b] - pts[a], pts[c] - pts[b]); };
    auto in_triangle = [&](glm::vec2 p, int a, int b, int c) {
        return cross2(pts[b] - pts[a], p - pts[a]) >= 0.f &&
               cross2(pts[c] - pts[b], p - pts[b]) >= 0.f &&
               cross2(pts[a] - pts[c], p - pts[c]) >= 0.f;
    };

    std::vector<std::vector<int>> polys;
    std::vector<int> ring(pts.size());
    std::iota(ring.begin(), ring.end(), 0);

    while (ring.size() > 3) {
        int m = (int)ring.size();
        int ear = -1, most_convex = 0;
        float best_turn = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < m && ear < 0; i++) {
            int   a = ring[(i + m - 1) % m], b = ring[i], c = ring[(i + 1) % m];
            float t = turn(a, b, c);
            if (t > best_turn) { best_turn = t; most_convex = i; }
            if (t <= 0.f) continue;
            bool blocked = false;
            for (int j = 0; j < m && !blocked; j++) {
                int v = ring[j];
                if (v == a || v == b || v == c) continue;
                if (pts[v] == pts[a] || pts[v] == pts[b] || pts[v] == pts[c]) continue;
                blocked = in_triangle(pts[v], a, b, c);
            }
            if (!blocked) ear = i;
        }
        // Self-touching outlines can leave no valid ear; clip the most convex corner anyway
        if (ear < 0) ear = most_convex;
        int a = ring[(ear + m - 1) % m], b = ring[ear], c = ring[(ear + 1) % m];
        if (turn(a, b, c) > 0.f) polys.push_back({ a, b, c });
        ring.erase(ring.begin() + ear);
    }
    if (turn(ring[0], ring[1], ring[2]) > 0.f) polys.push_back(ring);

    auto is_convex = [&](const std::vector<int>& p) {
        int k = (int)p.size();
        for (int i = 0; i < k; i++)
            if (turn(p[i], p[(i + 1) % k], p[(i + 2) % k]) < -1e-5f) return false;
        return true;
    };

    // Merge neighbours across their shared diagonal while the result stays convex
    for (bool merged = true; merged;) {
        merged = false;
        for (size_t i = 0; i < polys.size() && !merged; i++) {
            for (size_t j = i + 1; j < polys.size() && !merged; j++) {
                const auto& P = polys[i];
                const auto& Q = polys[j];
                int np = (int)P.size(), nq = (int)Q.size();
                if (np + nq - 2 > B2_MAX_POLYGON_VERTICES) continue;
                for (int pi = 0; pi < np && !merged; pi++) {
                    int a = P[pi], b = P[(pi + 1) % np];
                    for (int qi = 0; qi < nq && !merged; qi++) {
                        if (Q[qi] != b || Q[(qi + 1) % nq] != a) continue;
                        std::vector<int> joined;
                        for (int k = 0; k < np; k++) joined.push_back(P[(pi + 1 + k) % np]);  // b .. a
                        for (int k = 2; k < nq; k++) joined.push_back(Q[(qi + k) % nq]);      // past a .. before b
                        if (!is_convex(joined)) continue;
                        polys[i] = std::move(joined);
                        polys.erase(polys.begin() + j);
                        merged = true;
                    }
                }
            }
        }
    }

    std::vector<std::vector<glm::vec2>> out;
    for (const auto& p : polys) {
        std::vector<glm::vec2>& piece = out.emplace_back();
        for (int idx : p) piece.push_back(pts[idx]);
    }
    return out;
}

} // namespace

Box2DBackend::Box2DBackend()
{
    reset();
}

Box2DBackend::~Box2DBackend()
{
    if (!B2_IS_NULL(world_id)) b2DestroyWorld(world_id);
}

void Box2DBackend::reset()
{
    if (!B2_IS_NULL(world_id)) b2DestroyWorld(world_id);
    bodies.clear();
    joints.clear();

    b2SetLengthUnitsPerMeter(PIXELS_PER_METER);
    b2WorldDef def = b2DefaultWorldDef();
    def.enableSleep = false;
    world_id = b2CreateWorld(&def);

    b2BodyDef ground = b2DefaultBodyDef();
    ground_id = b2CreateBody(world_id, &ground);
}

void Box2DBackend::step(PhysicsWorld& world, float dt)
{
    b2World_SetGravity(world_id, { 0.f, world.gravity });
    joint_hertz      = 0.25f * (float)substeps / dt;
    step_dt          = dt;
    max_spring_hertz = 0.25f * joint_hertz;

    ZoneScoped;
    { ZoneScopedN("Sync bodies");  sync_bodies(world); }
    { ZoneScopedN("Sync joints");  sync_joints(world); }
    { ZoneScopedN("b2World_Step"); b2World_Step(world_id, dt, substeps); }
    { ZoneScopedN("Read back");    read_back(world, dt); }

    world.stats.step_ms = b2World_GetProfile(world_id).step;
}

void Box2DBackend::bodies_in_box(const PhysicsWorld& world, glm::vec2 min, glm::vec2 max,
                                 std::vector<uint32_t>& out) const
{
    out.clear();
    b2QueryFilter filter = b2DefaultQueryFilter();
    filter.categoryBits  = ~0ull;   
    filter.maskBits      = ~0ull;
    auto collect = [](b2ShapeId shape, void* context) {
        void* slot = b2Body_GetUserData(b2Shape_GetBody(shape));
        static_cast<std::vector<uint32_t>*>(context)->push_back((uint32_t)reinterpret_cast<uintptr_t>(slot));
        return true;
    };
    b2World_OverlapAABB(world_id, b2Pos_zero, { { min.x, min.y }, { max.x, max.y } }, filter, collect, &out);

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    std::erase_if(out, [&](uint32_t i) { return i >= world.bodies.size() || !world.active[i]; });
}

void Box2DBackend::destroy_body(BodyEntry& e)
{
    if (!B2_IS_NULL(e.id) && b2Body_IsValid(e.id)) b2DestroyBody(e.id);
    e = BodyEntry{};
}

void Box2DBackend::build_shapes(BodyEntry& e, const RigidBody& rb)
{
    shape_scratch.resize(b2Body_GetShapeCount(e.id));
    b2Body_GetShapes(e.id, shape_scratch.data(), (int)shape_scratch.size());
    for (b2ShapeId s : shape_scratch) b2DestroyShape(s, false);

    b2ShapeDef def = b2DefaultShapeDef();
    def.material.friction     = rb.friction;
    def.filter.categoryBits   = rb.collision_layer;
    def.filter.maskBits       = rb.collision_mask;
    def.updateBodyMass        = false;  
    def.invokeContactCreation = true;   

    for (const auto& piece : convex_decompose(rb.shape)) {
        std::array<b2Vec2, B2_MAX_POLYGON_VERTICES> verts;
        for (size_t k = 0; k < piece.size(); k++) verts[k] = to_b2(piece[k]);
        b2Hull hull = b2ComputeHull(verts.data(), (int)piece.size());
        if (hull.count < 3) continue;  
        b2Polygon poly = b2MakePolygon(&hull, 0.f);
        b2CreatePolygonShape(e.id, &def, &poly);
    }

    // Shapes were created without touching mass, which leaves it flagged stale until set
    if (e.type == b2_dynamicBody) b2Body_SetMassData(e.id, { rb.mass, { 0.f, 0.f }, rb.inertia });
    else                          b2Body_UpdateMassFromShapes(e.id);

    e.shape    = rb.shape;
    e.friction = rb.friction;
    e.layer    = rb.collision_layer;
    e.mask     = rb.collision_mask;
}

void Box2DBackend::sync_bodies(PhysicsWorld& world)
{
    if (bodies.size() < world.bodies.size()) bodies.resize(world.bodies.size());
    world.stats.num_bodies = 0;

    for (uint32_t i = 0; i < (uint32_t)bodies.size(); i++) {
        BodyEntry& e     = bodies[i];
        bool       alive = i < world.bodies.size() && world.active[i];
        if (!B2_IS_NULL(e.id) && (!alive || e.generation != world.generation[i])) destroy_body(e);
        if (!alive) continue;
        world.stats.num_bodies++;

        const RigidBody& rb = world.bodies[i];

        // Zero-mass bodies that move are Box2D's kinematic type
        b2BodyType type = rb.inv_mass > 0.f ? b2_dynamicBody
                        : (e.type == b2_kinematicBody || rb.velocity != glm::vec3(0.f)) ? b2_kinematicBody
                        : b2_staticBody;
        b2MassData mass { rb.mass, { 0.f, 0.f }, rb.inertia };  // body origin is the COM

        if (B2_IS_NULL(e.id)) {
            b2BodyDef def = b2DefaultBodyDef();
            def.type     = type;
            def.position = { rb.position.x, rb.position.y };
            def.rotation = b2MakeRot(rb.position.z);
            if (type != b2_staticBody) {
                def.linearVelocity  = { rb.velocity.x, rb.velocity.y };
                def.angularVelocity = rb.velocity.z;
            }
            def.userData = reinterpret_cast<void*>((uintptr_t)i);

            e.id         = b2CreateBody(world_id, &def);
            e.generation = world.generation[i];
            e.type       = type;
            build_shapes(e, rb);
            e.position = rb.position;
            e.velocity = rb.velocity;
            e.mass     = rb.mass;
            e.inertia  = rb.inertia;
            continue;
        }

        // Push whatever gameplay changed since the last read-back
        bool type_changed = e.type != type;
        if (type_changed) {
            b2Body_SetType(e.id, type);
            e.type = type;
        }

        if (rb.shape != e.shape) {
            build_shapes(e, rb);
        } else if (rb.friction != e.friction || rb.collision_layer != e.layer || rb.collision_mask != e.mask) {
            b2Filter filter = b2DefaultFilter();
            filter.categoryBits = rb.collision_layer;
            filter.maskBits     = rb.collision_mask;
            shape_scratch.resize(b2Body_GetShapeCount(e.id));
            b2Body_GetShapes(e.id, shape_scratch.data(), (int)shape_scratch.size());
            for (b2ShapeId s : shape_scratch) {
                if (rb.friction != e.friction) b2Shape_SetFriction(s, rb.friction);
                if (rb.collision_layer != e.layer || rb.collision_mask != e.mask) b2Shape_SetFilter(s, filter);
            }
            e.friction = rb.friction;
            e.layer    = rb.collision_layer;
            e.mask     = rb.collision_mask;
        }

        // SetType recomputes mass from shape area, so reapply ours after it too
        if (type == b2_dynamicBody && (type_changed || rb.mass != e.mass || rb.inertia != e.inertia))
            b2Body_SetMassData(e.id, mass);
        e.mass    = rb.mass;
        e.inertia = rb.inertia;

        if (rb.position != e.position) {
            b2Body_SetTransform(e.id, { rb.position.x, rb.position.y }, b2MakeRot(rb.position.z));
            e.position = rb.position;
        }
        if (type != b2_staticBody && (type_changed || rb.velocity != e.velocity)) {
            b2Body_SetLinearVelocity(e.id, { rb.velocity.x, rb.velocity.y });
            b2Body_SetAngularVelocity(e.id, rb.velocity.z);
        }
        e.velocity = rb.velocity;
    }
}

void Box2DBackend::sync_joints(PhysicsWorld& world)
{
    auto body_ok = [&](uint32_t i) {
        return i < world.bodies.size() && i < bodies.size() && world.active[i] && !B2_IS_NULL(bodies[i].id);
    };

    joints.resize(world.joints.size());
    uint32_t count = 0;
    for (uint32_t j = 0; j < (uint32_t)world.joints.size(); j++) {
        const JointSlot& slot = world.joints[j];
        const JointDef&  def  = slot.def;
        JointEntry&      e    = joints[j];
        bool live = slot.active && body_ok(def.body_a) && (def.world_anchored() || body_ok(def.body_b));

        bool valid = !B2_IS_NULL(e.id) && b2Joint_IsValid(e.id);
        bool keep  = valid && live && e.generation == slot.generation &&
                     e.def.type == def.type && e.def.body_a == def.body_a && e.def.body_b == def.body_b;
        if (keep && !def.world_anchored())
            keep = e.def.anchor_a == def.anchor_a && e.def.anchor_b == def.anchor_b &&
                   (def.type != JointType::Weld || e.def.target_angle == def.target_angle) &&
                   e.def.enable_limit == def.enable_limit &&
                   e.def.limit_min == def.limit_min && e.def.limit_max == def.limit_max &&
                   e.def.limit_center == def.limit_center;

        if (!keep) {
            if (valid) b2DestroyJoint(e.id);
            e = JointEntry{};
        }
        if (!live) continue;

        if (B2_IS_NULL(e.id)) {
            create_joint(e, def);
            e.generation = slot.generation;
        }
        update_joint(e, def);
        e.def = def;
        count++;
    }
    world.stats.num_joints = count;
}

void Box2DBackend::create_joint(JointEntry& e, const JointDef& def)
{
    b2BodyId a = def.world_anchored() ? ground_id : bodies[def.body_a].id;
    b2BodyId b = def.world_anchored() ? bodies[def.body_a].id : bodies[def.body_b].id;

    switch (def.type) {
    case JointType::Revolute: {
        b2RevoluteJointDef d = b2DefaultRevoluteJointDef();
        d.base.bodyIdA     = a;
        d.base.bodyIdB     = b;
        d.base.localFrameA = make_frame(def.anchor_a, -def.limit_center);
        d.base.localFrameB = make_frame(def.anchor_b);
        if (def.enable_limit) {
            d.enableLimit = true;
            d.lowerAngle  = std::max(-def.limit_max, -0.99f * B2_PI);
            d.upperAngle  = std::min(-def.limit_min,  0.99f * B2_PI);
        }
        e.id = b2CreateRevoluteJoint(world_id, &d);
        break;
    }
    case JointType::Weld: {
        // JointDef angles are angle_a - angle_b; the weld holds the two frames' rotations equal
        b2WeldJointDef d = b2DefaultWeldJointDef();
        d.base.bodyIdA     = a;
        d.base.bodyIdB     = b;
        d.base.localFrameA = make_frame(def.anchor_a);
        d.base.localFrameB = make_frame(def.anchor_b, def.target_angle);
        e.id = b2CreateWeldJoint(world_id, &d);
        break;
    }
    case JointType::AngleSpring:
    case JointType::Target: {
        b2MotorJointDef d = b2DefaultMotorJointDef();
        d.base.bodyIdA     = a;
        d.base.bodyIdB     = b;
        d.base.localFrameA = make_frame(def.target, def.target_angle);
        d.base.localFrameB = make_frame(def.type == JointType::Target ? def.anchor_a : glm::vec2(0.f));
        e.id = b2CreateMotorJoint(world_id, &d);
        break;
    }
    case JointType::Muscle: {
        b2MotorJointDef d = b2DefaultMotorJointDef();
        d.base.bodyIdA     = a;
        d.base.bodyIdB     = b;
        d.base.localFrameA = make_frame(def.anchor_a, -def.target_angle);
        d.base.localFrameB = make_frame(def.anchor_b);
        e.id = b2CreateMotorJoint(world_id, &d);
        break;
    }
    case JointType::Distance: {
        b2DistanceJointDef d = b2DefaultDistanceJointDef();
        d.base.bodyIdA     = a;
        d.base.bodyIdB     = b;
        d.base.localFrameA = make_frame(def.anchor_a);
        d.base.localFrameB = make_frame(def.anchor_b);
        d.length           = def.rest_length;
        e.id = b2CreateDistanceJoint(world_id, &d);
        e.def.rest_length = def.rest_length;
        break;
    }
    }

    e.def.target       = def.target;
    e.def.target_angle = def.target_angle;
    e.def.anchor_a     = def.anchor_a;
}

void Box2DBackend::update_joint(JointEntry& e, const JointDef& def)
{
    float hertz     = std::min(def.hertz, def.world_anchored() ? joint_hertz : max_spring_hertz);
    float max_force = std::min(def.max_force, FLT_MAX);

    if (e.tuned_hertz != joint_hertz) {
        float old_hertz, damping_ratio;
        b2Joint_GetConstraintTuning(e.id, &old_hertz, &damping_ratio);
        b2Joint_SetConstraintTuning(e.id, joint_hertz, damping_ratio);
        e.tuned_hertz = joint_hertz;
    }

    switch (def.type) {
    case JointType::Revolute: {
        float target = def.limit_center - def.target_angle;
        b2RevoluteJoint_SetTargetAngle(e.id, target);
        b2RevoluteJoint_EnableSpring(e.id, hertz > 0.f && !def.servo);
        b2RevoluteJoint_EnableMotor(e.id, def.servo);
        if (def.servo) {
            constexpr float SERVO_GAIN   = 0.15f;
            constexpr float FF_SMOOTHING = 0.3f;
            float error       = wrap_angle(target - b2RevoluteJoint_GetCurrentAngle(e.id));
            bool  same_joint  = e.def.body_a == def.body_a && e.def.body_b == def.body_b;
            float target_step = wrap_angle(def.target_angle - e.def.target_angle);
            float rate        = same_joint && std::abs(target_step) < 0.5f * B2_PI ? target_step / step_dt : 0.f;
            e.target_rate    += FF_SMOOTHING * (rate - e.target_rate);
            float speed       = SERVO_GAIN * error / step_dt - e.target_rate;
            b2RevoluteJoint_SetTargetMotorSpeed(e.id, speed);
            b2RevoluteJoint_SetMaxMotorTorque(e.id, max_force);
        } else if (hertz > 0.f) {
            b2RevoluteJoint_SetSpringHertz(e.id, hertz);
            b2RevoluteJoint_SetSpringDampingRatio(e.id, def.damping_ratio);
        }
        break;
    }
    case JointType::Weld:
        break;
    case JointType::AngleSpring:
        if (def.target_angle != e.def.target_angle)
            b2Joint_SetLocalFrameA(e.id, make_frame(glm::vec2(0.f), def.target_angle));
        b2MotorJoint_SetAngularHertz(e.id, hertz);
        b2MotorJoint_SetAngularDampingRatio(e.id, def.damping_ratio);
        b2MotorJoint_SetMaxSpringTorque(e.id, hertz > 0.f ? max_force : 0.f);
        break;
    case JointType::Muscle: {
        if (def.target_angle != e.def.target_angle)
            b2Joint_SetLocalFrameA(e.id, make_frame(def.anchor_a, -def.target_angle));
        float muscle_hertz = std::min(def.hertz, joint_hertz);
        b2MotorJoint_SetAngularHertz(e.id, muscle_hertz);
        b2MotorJoint_SetAngularDampingRatio(e.id, def.damping_ratio);
        b2MotorJoint_SetMaxSpringTorque(e.id, muscle_hertz > 0.f ? max_force : 0.f);
        break;
    }
    case JointType::Target:
        if (def.target != e.def.target)     b2Joint_SetLocalFrameA(e.id, make_frame(def.target));
        if (def.anchor_a != e.def.anchor_a) b2Joint_SetLocalFrameB(e.id, make_frame(def.anchor_a));
        b2MotorJoint_SetLinearHertz(e.id, hertz);
        b2MotorJoint_SetLinearDampingRatio(e.id, def.damping_ratio);
        b2MotorJoint_SetMaxSpringForce(e.id, hertz > 0.f ? max_force : 0.f);
        break;
    case JointType::Distance:
        if (def.rest_length != e.def.rest_length) b2DistanceJoint_SetRestLength(e.id, def.rest_length);
        b2DistanceJoint_EnableSpring(e.id, hertz > 0.f);
        b2DistanceJoint_SetSpringHertz(e.id, hertz);
        b2DistanceJoint_SetSpringDampingRatio(e.id, def.damping_ratio);
        b2DistanceJoint_SetSpringForceRange(e.id, -max_force, max_force);
        break;
    }
}

void Box2DBackend::read_back(PhysicsWorld& world, float dt)
{
    for (uint32_t i = 0; i < (uint32_t)bodies.size() && i < (uint32_t)world.bodies.size(); i++) {
        BodyEntry& e = bodies[i];
        if (!world.active[i] || B2_IS_NULL(e.id) || e.type == b2_staticBody) continue;

        RigidBody& rb = world.bodies[i];
        b2Pos  p = b2Body_GetPosition(e.id);
        b2Vec2 v = b2Body_GetLinearVelocity(e.id);
        // Box2D wraps rotation to [-pi, pi]; keep the world's angle continuous
        float  angle = rb.position.z + wrap_angle(b2Rot_GetAngle(b2Body_GetRotation(e.id)) - rb.position.z);

        rb.position = { (float)p.x, (float)p.y, angle };
        rb.velocity = { v.x, v.y, b2Body_GetAngularVelocity(e.id) };
        e.position = rb.position;
        e.velocity = rb.velocity;
    }

    // Joint reactions
    for (uint32_t j = 0; j < (uint32_t)joints.size() && j < (uint32_t)world.joints.size(); j++) {
        const JointEntry& e    = joints[j];
        JointSlot&        slot = world.joints[j];
        if (!slot.active || B2_IS_NULL(e.id) || !b2Joint_IsValid(e.id)) continue;
        b2Vec2 force = b2Joint_GetConstraintForce(e.id);
        slot.force  = { force.x, force.y };
        slot.torque = b2Joint_GetConstraintTorque(e.id);
    }

    // Contacts for get_contacts()/is_touching(), and fracture events from contact impulses
    world.contacts.clear();
    world.stats.num_contacts = 0;
    auto slot_of = [](b2BodyId id) { return (uint32_t)reinterpret_cast<uintptr_t>(b2Body_GetUserData(id)); };

    for (uint32_t i = 0; i < (uint32_t)bodies.size() && i < (uint32_t)world.bodies.size(); i++) {
        const BodyEntry& e = bodies[i];
        if (!world.active[i] || B2_IS_NULL(e.id) || e.type == b2_staticBody) continue;

        contact_scratch.resize(b2Body_GetContactCapacity(e.id));
        int n = b2Body_GetContactData(e.id, contact_scratch.data(), (int)contact_scratch.size());
        for (int c = 0; c < n; c++) {
            const b2ContactData& cd = contact_scratch[c];
            b2BodyId body_a = b2Shape_GetBody(cd.shapeIdA);
            uint32_t a = slot_of(body_a);
            uint32_t b = slot_of(b2Shape_GetBody(cd.shapeIdB));
            // Both bodies list the contact; take it once, from the lower non-static slot
            uint32_t other = (a == i) ? b : a;
            if (bodies[other].type != b2_staticBody && other < i) continue;

            const b2Manifold& m  = cd.manifold;
            b2Pos             pa = b2Body_GetPosition(body_a);
            const RigidBody&  ba = world.bodies[a];
            const RigidBody&  bb = world.bodies[b];
            bool check_a = ba.fracture_threshold > 0.f && ba.inv_mass != 0.f;
            bool check_b = bb.fracture_threshold > 0.f && bb.inv_mass != 0.f;

            auto& points = world.contacts[((uint64_t)a << 32) | b];
            for (int k = 0; k < m.pointCount; k++) {
                const b2ManifoldPoint& mp = m.points[k];
                glm::vec2 point { (float)pa.x + mp.anchorA.x, (float)pa.y + mp.anchorA.y };
                points.push_back({ point, { m.normal.x, m.normal.y }, -mp.separation });
                world.stats.num_contacts++;

                float fn = mp.totalNormalImpulse / dt;
                if (fn < 1.f) continue;
                if (check_a && fn > ba.fracture_threshold) world.pending_fractures.push_back({ a, point, fn });
                if (check_b && fn > bb.fracture_threshold) world.pending_fractures.push_back({ b, point, fn });
            }
        }
    }
}
