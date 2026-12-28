#include "shape_gen.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

// marching squares tables
static const int8_t SEG_TABLE[16][4] = {
    {-1, -1, -1, -1},  
    { 2,  3, -1, -1}, 
    { 1,  2, -1, -1},
    { 1,  3, -1, -1},  
    { 0,  1, -1, -1}, 
    { 0,  1,  2,  3},
    { 0,  2, -1, -1},
    { 0,  3, -1, -1},
    { 0,  3, -1, -1},
    { 0,  2, -1, -1},
    { 0,  3,  1,  2},
    { 0,  1, -1, -1},
    { 1,  3, -1, -1},
    { 1,  2, -1, -1},
    { 2,  3, -1, -1},
    {-1, -1, -1, -1},
};

static glm::vec2 edge_point(int edge, int col, int row, float vTL, float vTR, float vBR, float vBL, float threshold)
{
    auto lerp_t = [&](float va, float vb) -> float {
        float d = vb - va;
        return (std::abs(d) < 1e-6f) ? 0.5f : std::clamp((threshold - va) / d, 0.f, 1.f);
    };

    switch (edge) {
        case 0: { float t = lerp_t(vTL, vTR); return { col + t,          float(row)     }; }
        case 1: { float t = lerp_t(vTR, vBR); return { float(col + 1),   row + t        }; }
        case 2: { float t = lerp_t(vBL, vBR); return { col + t,          float(row + 1) }; }
        case 3: { float t = lerp_t(vTL, vBL); return { float(col),       row + t        }; }
        default: return {};
    }
}

std::vector<glm::vec2> marching_squares(const PixelGrid& grid)
{
    const float threshold = PixelGrid::SOLID_ALPHA;
    std::vector<glm::vec2> segments;
    segments.reserve(size_t(grid.width + grid.height) * 4);

    auto v = [&](int x, int y) -> float {
        return grid.in_bounds({ x, y }) ? grid.at({ x, y }).a : 0.f;
    };

    for (int row = -1; row < int(grid.height); row++) {
        for (int col = -1; col < int(grid.width); col++) {
            float vTL = v(col,     row);
            float vTR = v(col + 1, row);
            float vBR = v(col + 1, row + 1);
            float vBL = v(col,     row + 1);

            int idx = (vTL >= threshold ? 8 : 0) | (vTR >= threshold ? 4 : 0) |
                      (vBR >= threshold ? 2 : 0) | (vBL >= threshold ? 1 : 0);

            const int8_t* s = SEG_TABLE[idx];
            for (int k = 0; k < 4 && s[k] >= 0; k += 2) {
                segments.push_back(edge_point(s[k],     col, row, vTL, vTR, vBR, vBL, threshold));
                segments.push_back(edge_point(s[k + 1], col, row, vTL, vTR, vBR, vBL, threshold));
            }
        }
    }
    return segments;
}

namespace {
struct Key {
    int32_t x, y;
    bool operator==(const Key& o) const { return x == o.x && y == o.y; }
};
struct KeyHash {
    size_t operator()(const Key& k) const { return std::hash<int32_t>()(k.x) ^ (std::hash<int32_t>()(k.y) * 2654435761u); }
};
// 1024 scaling factor
Key quantize(glm::vec2 p) { return { int32_t(std::round(p.x * 1024.f)), int32_t(std::round(p.y * 1024.f)) }; }

float cross2(glm::vec2 a, glm::vec2 b) { return a.x * b.y - a.y * b.x; }
}

std::vector<Polygon> stitch_contours(const std::vector<glm::vec2>& segments)
{
    size_t n = segments.size() / 2;
    if (n == 0) return {};

    struct HalfEdge { size_t seg; bool is_a; };
    std::unordered_map<Key, std::vector<HalfEdge>, KeyHash> adj;
    adj.reserve(n * 2);
    for (size_t i = 0; i < n; i++) {
        adj[quantize(segments[i * 2    ])].push_back({ i, true  });
        adj[quantize(segments[i * 2 + 1])].push_back({ i, false });
    }

    std::vector<bool>    used(n, false);
    std::vector<Polygon> contours;

    for (size_t start = 0; start < n; start++) {
        if (used[start]) continue;

        Polygon contour;
        used[start] = true;
        contour.push_back(segments[start * 2    ]);
        contour.push_back(segments[start * 2 + 1]);

        while (true) {
            Key tail = quantize(contour.back());

            // close the loop once the tail reaches the start
            if (contour.size() > 2 && tail == quantize(contour.front())) {
                contour.pop_back();
                break;
            }

            // walk to the next unused segment connected to the tail
            auto it = adj.find(tail);
            if (it == adj.end()) break;

            bool found = false;
            for (HalfEdge& he : it->second) {
                if (used[he.seg]) continue;
                used[he.seg] = true;
                contour.push_back(he.is_a ? segments[he.seg * 2 + 1] : segments[he.seg * 2]);
                found = true;
                break;
            }
            if (!found) break;
        }

        if (contour.size() >= 3) contours.push_back(std::move(contour));
    }
    return contours;
}

static float point_segment_dist_sq(glm::vec2 p, glm::vec2 a, glm::vec2 b)
{
    glm::vec2 ab   = b - a;
    float     len2 = glm::dot(ab, ab);
    if (len2 < 1e-12f) return glm::dot(p - a, p - a);
    float     t    = std::clamp(glm::dot(p - a, ab) / len2, 0.f, 1.f);
    glm::vec2 d    = p - (a + t * ab);
    return glm::dot(d, d);
}

static void dp_recurse(const Polygon& pts, int s, int e, float eps2, std::vector<bool>& keep)
{
    if (e <= s + 1) return;

    float max_d2 = 0.f;
    int   max_i  = s;
    for (int i = s + 1; i < e; i++) {
        float d2 = point_segment_dist_sq(pts[i], pts[s], pts[e]);
        if (d2 > max_d2) { max_d2 = d2; max_i = i; }
    }
    if (max_d2 > eps2) {
        keep[max_i] = true;
        dp_recurse(pts, s,     max_i, eps2, keep);
        dp_recurse(pts, max_i, e,     eps2, keep);
    }
}

Polygon douglas_peucker(const Polygon& contour, float epsilon)
{
    if (contour.size() < 3) return contour;

    // repeat first vertex to close
    Polygon pts = contour;
    pts.push_back(contour[0]);

    std::vector<bool> keep(pts.size(), false);
    keep.front() = keep.back() = true;
    dp_recurse(pts, 0, int(pts.size()) - 1, epsilon * epsilon, keep);

    Polygon result;
    for (size_t i = 0; i + 1 < pts.size(); i++) // skip repeated points 
        if (keep[i]) result.push_back(pts[i]);
    return result;
}

std::vector<Polygon> convex_decompose(const Polygon& outline, int max_vertices)
{
    // duplicate and collinear points make degenerate ears
    Polygon pts;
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

    // counter-clockwise winding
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
        int   m = int(ring.size());
        int   ear = -1, most_convex = 0;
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
        // self-touching outlines can leave no valid ear; clip the most convex corner anyway
        if (ear < 0) ear = most_convex;
        int a = ring[(ear + m - 1) % m], b = ring[ear], c = ring[(ear + 1) % m];
        if (turn(a, b, c) > 0.f) polys.push_back({ a, b, c });
        ring.erase(ring.begin() + ear);
    }
    if (turn(ring[0], ring[1], ring[2]) > 0.f) polys.push_back(ring);

    auto is_convex = [&](const std::vector<int>& p) {
        int k = int(p.size());
        for (int i = 0; i < k; i++)
            if (turn(p[i], p[(i + 1) % k], p[(i + 2) % k]) < -1e-5f) return false;
        return true;
    };

    for (bool merged = true; merged;) {
        merged = false;
        for (size_t i = 0; i < polys.size() && !merged; i++) {
            for (size_t j = i + 1; j < polys.size() && !merged; j++) {
                const auto& P = polys[i];
                const auto& Q = polys[j];
                int np = int(P.size()), nq = int(Q.size());
                if (np + nq - 2 > max_vertices) continue;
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

    std::vector<Polygon> out;
    for (const auto& p : polys) {
        Polygon& piece = out.emplace_back();
        for (int idx : p) piece.push_back(pts[idx]);
    }
    return out;
}

std::vector<Polygon> generate_convex_shapes(const PixelGrid& grid, int max_vertices, float simplify_epsilon)
{
    auto contours = stitch_contours(marching_squares(grid));
    if (contours.empty()) return {};

    Polygon best;
    for (auto& c : contours) {
        Polygon simplified = douglas_peucker(c, simplify_epsilon);
        if (simplified.size() > best.size()) best = std::move(simplified);
    }

    // convert back to local space
    glm::vec2 offset = glm::vec2(0.5f) - grid.half_size();
    for (glm::vec2& v : best) v += offset;

    return convex_decompose(best, max_vertices);
}
