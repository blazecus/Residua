#include <src/game/game.h>
#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <tuple>
#include <tracy/Tracy.hpp>

void Game::SDL_setup() {
    SDL_SetMainReady();
    SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMECONTROLLER);

    SDL_WindowFlags window_flags = (SDL_WindowFlags)(SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE);

    // fit window
    float fit = std::min(float(settings.window_width) / CANVAS_WIDTH, float(settings.window_height) / CANVAS_HEIGHT);
    SDL_Rect usable;
    if (SDL_GetDisplayUsableBounds(0, &usable) == 0)
        fit = std::min({ fit, usable.w * 0.95f / CANVAS_WIDTH, usable.h * 0.90f / CANVAS_HEIGHT });
    uint32_t scale = std::max(uint32_t(fit), 1u);
    settings.window_width  = CANVAS_WIDTH  * scale;
    settings.window_height = CANVAS_HEIGHT * scale;

    _window = SDL_CreateWindow("Residua", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        settings.window_width, settings.window_height, window_flags);

    int32_t cursorData[2] = {0, 0};
    cursor = SDL_CreateCursor((Uint8*)cursorData, (Uint8*)cursorData, 8, 8, 4, 4);
    SDL_FreeCursor(cursor);
}

void Game::init() {
    settings = GameSettings::load();

    SDL_setup();

    client.init();

    engine.init({ settings.window_width, settings.window_height }, _window);
    engine.ui_callback = [this]() { draw_ui(); };

    physics.init(engine.sprites);
    load_test_scene();

    lastFrame = std::chrono::system_clock::now();
}

void Game::run() {
    SDL_Event e;
    bool bQuit = false;
    client.resetMouse(_window);

    while (!bQuit) {

        client.resetInput();
        while (SDL_PollEvent(&e) != 0) {
            if (e.type == SDL_QUIT)
                bQuit = true;

            if (e.type == SDL_WINDOWEVENT) {
                if (e.window.event == SDL_WINDOWEVENT_MINIMIZED) freeze_rendering = true;
                if (e.window.event == SDL_WINDOWEVENT_RESTORED)  freeze_rendering = false;
            }

            engine.process_renderer_input(e);
            client.processSDLEvent(e);
        }

        client.update();

        update_test_input();
        physics.step(delta);
        physics.draw(engine.sprites);

        if (!freeze_rendering) {
            engine._dt = delta;
            engine.draw_frame();
        }

        std::chrono::microseconds elapsed{ 0 };
        auto end = std::chrono::system_clock::now();
        while (fpsLimit && elapsed < frameTime) {
            elapsed = std::chrono::duration_cast<std::chrono::microseconds>(end - lastFrame);
            end = std::chrono::system_clock::now();
        }

        lastFrame = end;
        FrameMark;
    }
}

void Game::end() {
    physics.cleanup();
    engine.cleanup();
    SDL_DestroyWindow(_window);
    SDL_Quit();
}

void Game::draw_ui() {
    SpriteRenderer& sprites = engine.sprites;
    ImGui::Begin("Renderer");
    ImGui::Text("Frame time: %.2f ms", engine.stats.frametime);
    ImGui::Text("Sprites drawn: %u", sprites.drawn_last_frame());
    ImGui::Checkbox("FPS limit", &fpsLimit);
    ImGui::DragFloat2("Camera", &sprites.camera.x, 1.f);
    ImGui::Checkbox("Gap fill", &sprites.gap_fill);
    ImGui::ColorEdit3("Clear color", &engine.clear_color.x);
    ImGui::End();

    ImGui::Begin("Physics");
    ImGui::Text("Bodies: %zu", physics.bodies().size());
    ImGui::Text("Right mouse: erase pixels   P: drop a star   R: reset");
    ImGui::SliderFloat("Erase radius", &erase_radius, 1.f, 20.f);
    ImGui::DragFloat2("Gravity", &physics.gravity.x, 1.f);
    ImGui::SliderInt("Substeps", &physics.substeps, 1, 8);
    ImGui::End();
}

void Game::load_test_scene() {
    physics.clear();

    PixelBodyDesc ground;
    ground.type     = b2_staticBody;
    ground.position = { CANVAS_WIDTH * 0.5f, CANVAS_HEIGHT - 97.f * 0.5f };
    ground.layer    = 0;
    physics.create("../assets/physics/terrain_hill.png", ground);

    PixelBodyDesc prop;
    for (auto [path, x, y] : { std::tuple { "../assets/physics/chair.png", 140.f, 60.f },
                               std::tuple { "../assets/physics/star.png",  240.f, 30.f },
                               std::tuple { "../assets/physics/boom.png",  340.f, 50.f } }) {
        prop.position = { x, y };
        physics.create(path, prop);
    }
}

glm::vec2 Game::mouse_world() const {
    int mx, my;
    SDL_GetMouseState(&mx, &my);
    return engine.window_to_canvas({ float(mx), float(my) }) + engine.sprites.camera;
}

void Game::update_test_input() {
    bool mouse_free = !ImGui::GetIO().WantCaptureMouse;
    bool keys_free  = !ImGui::GetIO().WantCaptureKeyboard;
    const Uint8* keys = SDL_GetKeyboardState(nullptr);

    static bool p_was_down = false, r_was_down = false;
    bool p_down = keys_free && keys[SDL_SCANCODE_P];
    bool r_down = keys_free && keys[SDL_SCANCODE_R];

    if (mouse_free && (SDL_GetMouseState(nullptr, nullptr) & SDL_BUTTON(SDL_BUTTON_RIGHT)))
        physics.erase_circle(mouse_world(), erase_radius);

    if (p_down && !p_was_down) {
        PixelBodyDesc star;
        star.position = mouse_world();
        physics.create("../assets/physics/star.png", star);
    }
    if (r_down && !r_was_down) load_test_scene();

    p_was_down = p_down;
    r_was_down = r_down;
}
