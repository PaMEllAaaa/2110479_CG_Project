cmake_minimum_required(VERSION 3.24)

project(CGFluidHeadless LANGUAGES CXX)

find_package(Vulkan 1.3 REQUIRED)

add_executable(cg_fluid_headless
    src/main.cpp
)

target_compile_features(cg_fluid_headless PRIVATE cxx_std_20)
target_link_libraries(cg_fluid_headless PRIVATE Vulkan::Vulkan)

if(NOT Vulkan_GLSLC_EXECUTABLE)
    message(FATAL_ERROR "The Vulkan SDK glslc compiler is required.")
endif()

set(CG_SMOKE_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/vulkan_smoke.comp")
set(CG_SMOKE_SHADER_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/vulkan_smoke.comp.spv")

add_custom_command(
    OUTPUT "${CG_SMOKE_SHADER_OUTPUT}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory
            "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${Vulkan_GLSLC_EXECUTABLE}"
            --target-env=vulkan1.3
            -o "${CG_SMOKE_SHADER_OUTPUT}"
            "${CG_SMOKE_SHADER_SOURCE}"
    DEPENDS "${CG_SMOKE_SHADER_SOURCE}"
    VERBATIM
)

add_custom_target(cg_fluid_shaders DEPENDS "${CG_SMOKE_SHADER_OUTPUT}")
add_dependencies(cg_fluid_headless cg_fluid_shaders)
target_compile_definitions(
    cg_fluid_headless
    PRIVATE CG_SMOKE_SHADER_PATH="${CG_SMOKE_SHADER_OUTPUT}"
)

if(MSVC)
    target_compile_options(cg_fluid_headless PRIVATE /W4 /permissive-)
else()
    target_compile_options(cg_fluid_headless PRIVATE -Wall -Wextra -Wpedantic)
endif()
