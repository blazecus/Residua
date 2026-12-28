#pragma once

#include <src/game/client.h>
#include <src/game/settings.h>
#include <src/renderer/residua_engine.h>
#include <src/physics/physics.h>
#include <chrono>

class Game {
public:

    GameSettings settings;
    struct SDL_Window* _window { nullptr };

    SDL_Cursor* cursor { nullptr };

    ResiduaEngine engine;
    Physics       physics;

    bool freeze_rendering { false };
    bool fpsLimit = true;

    uint16_t fps = 60;
    float delta = 1.0f / fps;
    std::chrono::microseconds frameTime{ 1000000 / fps };
    std::chrono::system_clock::time_point lastFrame;

    Client client;

    float erase_radius { 4.f };

    void SDL_setup();
    void init();
    void run();
    void end();

private:
    void draw_ui();
    void load_test_scene();
    void update_test_input();
    glm::vec2 mouse_world() const;
};
