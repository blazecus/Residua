#include "pixel_grid.h"

#include <stb_image.h>
#include <fmt/core.h>
#include <algorithm>

PixelGrid PixelGrid::load(const std::string& path)
{
    int w, h, channels;
    stbi_uc* data = stbi_load(path.c_str(), &w, &h, &channels, STBI_rgb_alpha);
    if (!data) {
        fmt::print("PixelGrid: failed to load {}\n", path);
        return {};
    }
    PixelGrid grid { uint32_t(w), uint32_t(h) };
    for (size_t i = 0; i < grid.pixels.size(); i++)
        grid.pixels[i] = glm::vec4(data[i * 4 + 0], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]) / 255.f;
    stbi_image_free(data);
    return grid;
}

void PixelGrid::clear_faint()
{
    for (glm::vec4& p : pixels)
        if (p.a < SOLID_ALPHA) p = glm::vec4(0.f);
}

std::vector<PixelIsland> find_islands(const PixelGrid& grid)
{
    std::vector<PixelIsland> islands;
    std::vector<uint8_t>     seen(grid.pixels.size(), 0);
    std::vector<glm::ivec2>  stack;

    for (int y = 0; y < int(grid.height); y++) {
        for (int x = 0; x < int(grid.width); x++) {
            glm::ivec2 start { x, y };
            if (seen[size_t(y) * grid.width + x] || !grid.solid(start)) continue;

            PixelIsland& island = islands.emplace_back();
            island.min = island.max = start;
            seen[size_t(y) * grid.width + x] = 1;
            stack.push_back(start);

            while (!stack.empty()) {
                glm::ivec2 p = stack.back();
                stack.pop_back();
                island.pixels.push_back(p);
                island.min = glm::min(island.min, p);
                island.max = glm::max(island.max, p);

                for (glm::ivec2 d : { glm::ivec2(1, 0), glm::ivec2(-1, 0), glm::ivec2(0, 1), glm::ivec2(0, -1) }) {
                    glm::ivec2 n = p + d;
                    if (!grid.solid(n)) continue;
                    uint8_t& s = seen[size_t(n.y) * grid.width + n.x];
                    if (s) continue;
                    s = 1;
                    stack.push_back(n);
                }
            }
        }
    }

    std::sort(islands.begin(), islands.end(),
              [](const PixelIsland& a, const PixelIsland& b) { return a.pixels.size() > b.pixels.size(); });
    return islands;
}

PixelGrid extract_island(const PixelGrid& grid, const PixelIsland& island)
{
    glm::ivec2 size = island.max - island.min + 1;
    PixelGrid  out { uint32_t(size.x), uint32_t(size.y) };
    for (glm::ivec2 p : island.pixels)
        out.at(p - island.min) = grid.at(p);
    return out;
}

PixelMass compute_mass(const PixelGrid& grid, float density)
{
    PixelMass m;
    glm::vec2 sum(0.f);
    for (int y = 0; y < int(grid.height); y++)
        for (int x = 0; x < int(grid.width); x++)
            if (grid.solid({ x, y })) {
                sum += grid.local_center({ x, y });
                m.count++;
            }
    if (m.count == 0) return m;

    m.center = sum / float(m.count);
    m.mass   = density * float(m.count);

    float inertia = 0.f;
    for (int y = 0; y < int(grid.height); y++)
        for (int x = 0; x < int(grid.width); x++)
            if (grid.solid({ x, y })) {
                glm::vec2 r = grid.local_center({ x, y }) - m.center;
                inertia += glm::dot(r, r) + 1.f / 6.f;
            }
    m.inertia = density * inertia;
    return m;
}
