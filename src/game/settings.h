#pragma once

#include <cstdint>

struct GameSettings {
    uint32_t window_width  = 1700;
    uint32_t window_height = 900;

    static GameSettings load(const char* path = "../settings.cfg");
};
