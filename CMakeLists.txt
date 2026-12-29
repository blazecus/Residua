cmake_minimum_required(VERSION 3.24)

project("Residua" LANGUAGES C CXX)

find_package(Vulkan 1.4 REQUIRED)

add_subdirectory(third_party)

include(FetchContent)

FetchContent_Declare(
  nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(JSON_BuildTests OFF CACHE INTERNAL "")
set(JSON_Install    OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(nlohmann_json)

FetchContent_Declare(
  box2d
  GIT_REPOSITORY https://github.com/erincatto/box2d.git
  GIT_TAG        v3.2.0
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(box2d)

option(RESIDUA_TRACY "Build with the Tracy profiler client" ON)
FetchContent_Declare(
  tracy
  GIT_REPOSITORY https://github.com/wolfpld/tracy.git
  GIT_TAG        v0.14.1
  GIT_SHALLOW    TRUE
)
set(TRACY_ENABLE         ${RESIDUA_TRACY} CACHE BOOL "" FORCE)
set(TRACY_ON_DEMAND      ON               CACHE BOOL "" FORCE)
set(TRACY_ONLY_LOCALHOST ON               CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(tracy)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/bin")

add_executable(Residua
  src/main.cpp
  src/renderer/residua_engine.cpp
  src/renderer/residua_engine.h
  src/renderer/vk_helpers/vk_types.h
  src/renderer/vk_helpers/vk_images.cpp
  src/renderer/vk_helpers/vk_images.h
  src/renderer/vk_helpers/vk_initializers.cpp
  src/renderer/vk_helpers/vk_initializers.h
  src/renderer/vk_helpers/vk_pipelines.cpp
  src/renderer/vk_helpers/vk_pipelines.h
  src/renderer/vk_helpers/vk_descriptors.cpp
  src/renderer/vk_helpers/vk_descriptors.h
  src/renderer/sprite_renderer.cpp
  src/renderer/sprite_renderer.h
  src/renderer/body_renderer.cpp
  src/renderer/body_renderer.h
  src/game/game.cpp
  src/game/game.h
  src/game/client.cpp
  src/game/client.h
  src/game/input_manager.h
  src/game/settings.cpp
  src/game/settings.h
  src/physics/physics.cpp
  src/physics/physics.h
  src/physics/pixel_grid.cpp
  src/physics/pixel_grid.h
  src/physics/shape_gen.cpp
  src/physics/shape_gen.h
  src/physics/character/muscle.cpp
  src/physics/character/muscle.h
)

set_property(TARGET Residua PROPERTY CXX_STANDARD 20)
target_compile_definitions(Residua PUBLIC GLM_FORCE_DEPTH_ZERO_TO_ONE)
target_include_directories(Residua PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(Residua PUBLIC
  vma glm Vulkan::Vulkan fmt::fmt stb_image SDL2::SDL2 vkbootstrap imgui
  nlohmann_json::nlohmann_json box2d::box2d Tracy::TracyClient)
target_precompile_headers(Residua PUBLIC
  <optional> <vector> <memory> <string> <unordered_map>
  <glm/mat4x4.hpp> <glm/vec4.hpp> <vulkan/vulkan.h>)

add_custom_command(TARGET Residua POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:Residua> $<TARGET_FILE_DIR:Residua>
  COMMAND_EXPAND_LISTS
)

set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT Residua)

find_program(GLSL_VALIDATOR glslangValidator HINTS /usr/bin /usr/local/bin $ENV{VULKAN_SDK}/Bin/ $ENV{VULKAN_SDK}/Bin32/)

file(GLOB_RECURSE GLSL_SOURCE_FILES CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/shaders/*.frag"
  "${PROJECT_SOURCE_DIR}/shaders/*.vert"
  "${PROJECT_SOURCE_DIR}/shaders/*.comp"
)
file(GLOB_RECURSE GLSL_HEADER_FILES CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/shaders/*.glsl"
)

set(SPIRV_BINARY_FILES "")
foreach(GLSL ${GLSL_SOURCE_FILES})
  get_filename_component(FILE_NAME ${GLSL} NAME)
  set(SPIRV "${PROJECT_SOURCE_DIR}/shaders/${FILE_NAME}.spv")
  add_custom_command(
    OUTPUT ${SPIRV}
    COMMAND ${GLSL_VALIDATOR} -V --target-env vulkan1.4 ${GLSL} -I${PROJECT_SOURCE_DIR}/shaders -o ${SPIRV}
    DEPENDS ${GLSL} ${GLSL_HEADER_FILES})
  list(APPEND SPIRV_BINARY_FILES ${SPIRV})
endforeach()

add_custom_target(Shaders DEPENDS ${SPIRV_BINARY_FILES})
add_dependencies(Residua Shaders)
