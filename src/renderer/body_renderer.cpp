#include "body_renderer.h"

#include <src/physics/physics.h>
#include <tracy/Tracy.hpp>

void BodyRenderer::draw(const Physics& physics, SpriteRenderer& sprites)
{
    ZoneScoped;
    frame++;

    for (const auto& pb : physics.bodies()) {
        if (pb->removed()) continue;
        const PixelGrid& grid = pb->grid;

        auto [it, added] = entries.try_emplace(pb->id);
        Entry& entry = it->second;
        if (added)
            entry.sprite = sprites.create(grid.width, grid.height, grid.pixels.data());
        else if (entry.revision != pb->revision)
            sprites.update(entry.sprite, grid.pixels.data());
        entry.revision  = pb->revision;
        entry.last_seen = frame;

        sprites.draw(entry.sprite, pb->body.position(), pb->body.angle(), pb->desc.layer);
    }

    // forget bodies that are gone
    std::erase_if(entries, [&](const auto& e) { return e.second.last_seen != frame; });
}
