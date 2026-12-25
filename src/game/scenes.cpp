#include "scenes.h"
#include <src/renderer/residua_engine.h>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <limits>
#include <cmath>
#include <algorithm>
#include <fmt/core.h>

void SceneManager::init(PhysicsEngine* phys, ResiduaEngine* eng,
                        const LoadedBodyImage* ball, const LoadedBodyImage* cs,
                        const LoadedBodyImage* st)
{
    physics = phys; engine = eng;
    ball_image = ball; cshape = cs; star = st;
    player.load_assets();
    ragdoll.load_assets();
}

void SceneManager::clear() {
    player.despawn();
    ragdoll.despawn();
    physics->clear();
    current_scene = -1;
}

void SceneManager::apply_inputs(const InputManager::Inputs& inputs, glm::vec2 aim_pos)
{
    player.apply_inputs(
        inputs.flou(InputManager::RIGHT) - inputs.flou(InputManager::LEFT),
        inputs.blou(InputManager::CROUCH),
        inputs.blou(InputManager::JUMP),
        aim_pos
    );
    ragdoll.apply_inputs(
        inputs.flou(InputManager::RIGHT) - inputs.flou(InputManager::LEFT),
        inputs.blou(InputManager::CROUCH),
        aim_pos
    );
}

void SceneManager::set_use_ragdoll(bool ragdoll_on) {
    if (ragdoll_on == use_ragdoll) return;
    use_ragdoll = ragdoll_on;
    if (ragdoll_on && player.is_valid()) {
        glm::vec2 pos = player.position();
        player.despawn();
        ragdoll.spawn(*physics, *engine, pos);
    } else if (!ragdoll_on && ragdoll.is_valid()) {
        glm::vec2 pos = ragdoll.position();
        ragdoll.despawn();
        player.spawn(*physics, *engine, pos);
    }
}

void SceneManager::update(float dt, bool apply_controls) {
    player.update(dt, apply_controls);
    ragdoll.update(dt, apply_controls);

    if (player.is_valid() || ragdoll.is_valid()) {
        glm::vec2 ppos = ragdoll.is_valid() ? ragdoll.position() : player.position();
        float max_x = world_w - float(PHYSICS_WIDTH);
        float max_y = world_h - float(PHYSICS_HEIGHT);
        camera_offset.x = std::clamp(ppos.x - float(PHYSICS_WIDTH)  * 0.5f, 0.f, std::max(0.f, max_x));
        camera_offset.y = std::clamp(ppos.y - float(PHYSICS_HEIGHT) * 0.5f, 0.f, std::max(0.f, max_y));
    }
}

void SceneManager::load(int idx) {
    clear();
    current_scene = idx;
    load_file(SCENE_LIST[idx].path);
}

uint32_t SceneManager::spawn_body(const LoadedBodyImage& img, glm::vec2 world_pos) {
    RigidBody rb;
    rb.sprite = img;
    rb.compute_mass_properties();
    rb.generate_shape();
    rb.position            = glm::vec3(world_pos, 0.f);
    rb.fracture_threshold  = 100000000.f; // raised 10x -- bodies were fracturing too easily
    return physics->add_body(engine, std::move(rb));
}

static LoadedBodyImage make_rect_image(uint32_t w, uint32_t h) {
    LoadedBodyImage img;
    img.width = w; img.height = h;
    img.pixels.assign(w * h, glm::vec4(1.f));
    return img;
}

static RigidBody make_body(const LoadedBodyImage& img, float x, float y,
                            bool is_static, float density = 1.f) {
    RigidBody rb;
    rb.sprite   = img;
    rb.density  = density;
    rb.compute_mass_properties(density);
    rb.generate_shape();
    rb.position = glm::vec3(x, y, 0.f);
    if (is_static)
        rb.mass = rb.inertia = rb.inv_mass = rb.inv_inertia = 0.f;
    return rb;
}

// depends on physics backend
static float stiffness_to_hertz(float stiffness, float inv_mass_sum) {
    if (!(stiffness > 0.f) || !(inv_mass_sum > 0.f) || !std::isfinite(inv_mass_sum)) return 0.f;
    return std::sqrt(stiffness * inv_mass_sum) / 6.28318530718f;
}

using Fields = std::unordered_map<std::string, std::string>;

static Fields parse_fields(std::istringstream& ss) {
    Fields f;
    std::string token;
    while (ss >> token) {
        auto eq = token.find('=');
        if (eq != std::string::npos)
            f[token.substr(0, eq)] = token.substr(eq + 1);
    }
    return f;
}

static float getf(const Fields& f, const char* key, float def = 0.f) {
    auto it = f.find(key);
    if (it == f.end()) return def;
    try { return std::stof(it->second); } catch (...) { return def; }
}

static uint32_t getu(const Fields& f, const char* key, uint32_t def = 0u) {
    auto it = f.find(key);
    if (it == f.end()) return def;
    try { return (uint32_t)std::stoul(it->second, nullptr, 0); } catch (...) { return def; }
}

static std::string gets(const Fields& f, const char* key, const char* def = "") {
    auto it = f.find(key);
    return it != f.end() ? it->second : def;
}

void SceneManager::load_file(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        fmt::print("SceneManager: could not open '{}'\n", path);
        return;
    }

    camera_offset = {0.f, 0.f};
    world_w = 1e9f;
    world_h = 1e9f;

    std::vector<uint32_t> body_idx;
    std::unordered_map<std::string, LoadedBodyImage> img_cache;

    auto add_spring = [&](uint32_t a, uint32_t b, glm::vec2 anchor_a, glm::vec2 anchor_b,
                          float rest, float stiffness) {
        const auto& bodies = physics->world.bodies;
        JointDef def;
        def.type        = JointType::Distance;
        def.body_a      = a;
        def.body_b      = b;
        def.anchor_a    = anchor_a;
        def.anchor_b    = anchor_b;
        def.rest_length = rest;
        def.hertz       = stiffness_to_hertz(stiffness, bodies[a].inv_mass + bodies[b].inv_mass);
        physics->add_joint(def);
    };

    std::string line;
    while (std::getline(file, line)) {
        auto comment = line.find('#');
        if (comment != std::string::npos) line.resize(comment);

        std::istringstream ss(line);
        std::string kw;
        if (!(ss >> kw)) continue;

        if (kw == "world") {
            auto f = parse_fields(ss);
            world_w = getf(f, "w", float(PHYSICS_WIDTH));
            world_h = getf(f, "h", float(PHYSICS_HEIGHT));
        }
        else if (kw == "player") {
            auto f = parse_fields(ss);
            float x = getf(f, "x", float(PHYSICS_WIDTH)  * 0.5f);
            float y = getf(f, "y", float(PHYSICS_HEIGHT) * 0.5f);
            if (use_ragdoll) ragdoll.spawn(*physics, *engine, {x, y});
            else             player.spawn(*physics, *engine, {x, y});
        }
        else if (kw == "rect") {
            auto f = parse_fields(ss);
            std::string type = gets(f, "type", "rb");
            float cx   = getf(f, "cx");
            float cy   = getf(f, "cy");
            float w    = getf(f, "w", 1.f);
            float h    = getf(f, "h", 1.f);
            uint32_t layer  = getu(f, "layer",   1u);
            uint32_t mask   = getu(f, "mask",    0xFFFFFFFFu);
            float density   = getf(f, "density", 1.f);
            float ang_damp  = getf(f, "ang_damp", 1.f);

            auto img = make_rect_image(std::max(1u, (uint32_t)std::round(w)),
                                       std::max(1u, (uint32_t)std::round(h)));
            bool is_static = (type == "sb");
            RigidBody rb = make_body(img, cx, cy, is_static, density);
            rb.collision_layer = layer;
            rb.collision_mask  = mask;
            rb.angular_damping = ang_damp;
            body_idx.push_back(physics->add_body(engine, std::move(rb)));
        }
        else if (kw == "body") {
            auto f = parse_fields(ss);
            std::string type     = gets(f, "type", "rb");
            float x              = getf(f, "x");
            float y              = getf(f, "y");
            std::string img_path = gets(f, "img");
            uint32_t layer  = getu(f, "layer",   1u);
            uint32_t mask   = getu(f, "mask",    0xFFFFFFFFu);
            float density   = getf(f, "density", 1.f);
            float ang_damp  = getf(f, "ang_damp", 1.f);

            if (img_path.empty()) continue;
            auto it = img_cache.find(img_path);
            if (it == img_cache.end())
                it = img_cache.emplace(img_path, load_body_image(img_path.c_str())).first;

            bool is_static = (type == "sb");
            RigidBody rb = make_body(it->second, x, y, is_static, density);
            rb.collision_layer = layer;
            rb.collision_mask  = mask;
            rb.angular_damping = ang_damp;
            body_idx.push_back(physics->add_body(engine, std::move(rb)));
        }
        else if (kw == "wall") {
            auto f = parse_fields(ss);
            float cx = getf(f, "cx");
            float cy = getf(f, "cy");
            float w  = getf(f, "w",  1.f);
            float h  = getf(f, "h",  1.f);
            body_idx.push_back(physics->add_static_rect(engine, {cx, cy}, w, h));
        }
        else if (kw == "spring") {
            auto f = parse_fields(ss);
            int iA = (int)getu(f, "bodyA");
            int iB = (int)getu(f, "bodyB");
            float rAx       = getf(f, "rAx");
            float rAy       = getf(f, "rAy");
            float rBx       = getf(f, "rBx");
            float rBy       = getf(f, "rBy");
            float rest      = getf(f, "rest");
            float stiffness = getf(f, "stiffness", 1000.f);
            if (iA < 0 || iA >= (int)body_idx.size()) continue;
            if (iB < 0 || iB >= (int)body_idx.size()) continue;

            add_spring(body_idx[iA], body_idx[iB], glm::vec2(rAx, rAy), glm::vec2(rBx, rBy),
                       rest, stiffness);
        }
        else if (kw == "grid") {
            // soft body generation
            // TODO: move to separate function 
            auto f = parse_fields(ss);
            int   rows     = (int)getu(f, "rows",    10u);
            int   cols     = (int)getu(f, "cols",    10u);
            float cx       = getf(f, "cx",      240.f);
            float cy       = getf(f, "cy",      135.f);
            float spacing  = getf(f, "spacing",  12.f);
            float bw       = getf(f, "w",         8.f);
            float bh       = getf(f, "h",         8.f);
            uint32_t layer = getu(f, "layer",      4u);
            uint32_t mask  = getu(f, "mask",       1u);
            float density  = getf(f, "density",   0.5f);
            float ang_damp = getf(f, "ang_damp",  0.95f);
            float stiffness= getf(f, "stiffness",3000.f);
            bool static_top= getu(f, "static_top", 0u) != 0u;
            bool shear     = getu(f, "shear",      1u) != 0u;
            float shear_k  = getf(f, "shear_stiffness", stiffness * 0.5f);

            float x0 = cx - (cols - 1) * spacing * 0.5f;
            float y0 = cy - (rows - 1) * spacing * 0.5f;

            uint32_t base = (uint32_t)body_idx.size();
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    bool is_static = static_top && (r == 0);
                    auto img = make_rect_image(
                        std::max(1u, (uint32_t)std::round(bw)),
                        std::max(1u, (uint32_t)std::round(bh)));
                    RigidBody rb = make_body(img, x0 + c * spacing, y0 + r * spacing,
                                              is_static, density);
                    rb.collision_layer = layer;
                    rb.collision_mask  = mask;
                    rb.angular_damping = ang_damp;
                    body_idx.push_back(physics->add_body(engine, std::move(rb)));
                }
            }

            auto gi = [&](int r, int c) -> uint32_t {
                return body_idx[base + (uint32_t)(r * cols + c)];
            };

            float rest_s = spacing;
            float rest_d = spacing * 1.4142135f;

            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols - 1; c++)
                    add_spring(gi(r,c), gi(r,c+1), glm::vec2(0.f), glm::vec2(0.f), rest_s, stiffness);

            for (int r = 0; r < rows - 1; r++)
                for (int c = 0; c < cols; c++)
                    add_spring(gi(r,c), gi(r+1,c), glm::vec2(0.f), glm::vec2(0.f), rest_s, stiffness);

            if (shear) {
                for (int r = 0; r < rows - 1; r++) {
                    for (int c = 0; c < cols - 1; c++) {
                        add_spring(gi(r,c),   gi(r+1,c+1), glm::vec2(0.f), glm::vec2(0.f), rest_d, shear_k);
                        add_spring(gi(r,c+1), gi(r+1,c),   glm::vec2(0.f), glm::vec2(0.f), rest_d, shear_k);
                    }
                }
            }
        }
        else if (kw == "joint") {
            auto f = parse_fields(ss);
            int iA = (int)getu(f, "bodyA");
            int iB = (int)getu(f, "bodyB");
            float rAx  = getf(f, "rAx");
            float rAy  = getf(f, "rAy");
            float rBx  = getf(f, "rBx");
            float rBy  = getf(f, "rBy");
            float bend = getf(f, "bend", 0.f);
            if (iA < 0 || iA >= (int)body_idx.size()) continue;
            if (iB < 0 || iB >= (int)body_idx.size()) continue;

            // bend= is an angular stiffness holding the bodies' initial relative angle
            const auto& bodies = physics->world.bodies;
            const RigidBody& ba = bodies[body_idx[iA]];
            const RigidBody& bb = bodies[body_idx[iB]];
            JointDef def;
            def.type         = JointType::Revolute;
            def.body_a       = body_idx[iA];
            def.body_b       = body_idx[iB];
            def.anchor_a     = glm::vec2(rAx, rAy);
            def.anchor_b     = glm::vec2(rBx, rBy);
            def.target_angle = ba.position.z - bb.position.z;
            def.hertz        = stiffness_to_hertz(bend, ba.inv_inertia + bb.inv_inertia);
            physics->add_joint(def);
        }
    }
}
