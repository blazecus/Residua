#pragma once

#include "pixel_grid.h"
#include <glm/glm.hpp>
#include <vector>

using Polygon = std::vector<glm::vec2>;

// Turns a pixel grid into convex polygons for collision
std::vector<Polygon> generate_convex_shapes(const PixelGrid& grid, int max_vertices, float simplify_epsilon = 0.5f);

std::vector<glm::vec2> marching_squares(const PixelGrid& grid);         
std::vector<Polygon>   stitch_contours(const std::vector<glm::vec2>& segments);
Polygon                douglas_peucker(const Polygon& contour, float epsilon);
std::vector<Polygon>   convex_decompose(const Polygon& outline, int max_vertices);
