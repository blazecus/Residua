#pragma once

#include <glm/glm.hpp>
#include <cstdint>
#include <string>
#include <vector>

// cpu sprite
struct PixelGrid {
    static constexpr float SOLID_ALPHA = 0.5f;

    uint32_t               width  { 0 };
    uint32_t               height { 0 };
    std::vector<glm::vec4> pixels;

    PixelGrid() = default;
    PixelGrid(uint32_t w, uint32_t h) : width(w), height(h), pixels(size_t(w) * h, glm::vec4(0.f)) {}

    static PixelGrid load(const std::string& path);

    void clear_faint();

    bool in_bounds(glm::ivec2 p) const { return p.x >= 0 && p.y >= 0 && p.x < int(width) && p.y < int(height); }
    bool solid(glm::ivec2 p) const     { return in_bounds(p) && at(p).a >= SOLID_ALPHA; }

    glm::vec4&       at(glm::ivec2 p)       { return pixels[size_t(p.y) * width + p.x]; }
    const glm::vec4& at(glm::ivec2 p) const { return pixels[size_t(p.y) * width + p.x]; }

    glm::vec2 local_center(glm::ivec2 p) const { return glm::vec2(p) + 0.5f - half_size(); }
    glm::vec2 half_size() const                { return glm::vec2(float(width), float(height)) * 0.5f; }
};

// connected group of pixels
struct PixelIsland {
    std::vector<glm::ivec2> pixels;
    glm::ivec2 min { 0 }, max { 0 };  
};

std::vector<PixelIsland> find_islands(const PixelGrid& grid);

PixelGrid extract_island(const PixelGrid& grid, const PixelIsland& island);

struct PixelMass {
    float     mass    { 0.f };
    glm::vec2 center  { 0.f };   
    float     inertia { 0.f };  
    uint32_t  count   { 0 };   
};
PixelMass compute_mass(const PixelGrid& grid, float density);
