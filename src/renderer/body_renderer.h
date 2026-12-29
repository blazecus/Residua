#pragma once

#include "sprite_renderer.h"

#include <cstdint>
#include <unordered_map>

class Physics;

class BodyRenderer {
public:
    void draw(const Physics& physics, SpriteRenderer& sprites);

private:
    struct Entry {
        SpriteId sprite;
        uint32_t revision  { 0 };
        uint64_t last_seen { 0 };
    };

    std::unordered_map<uint64_t, Entry> entries;   // by PixelBody::id
    uint64_t                            frame { 0 };
};
