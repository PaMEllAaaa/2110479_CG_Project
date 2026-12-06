cmake_minimum_required(VERSION 3.24)

project(CGFluidHeadless LANGUAGES CXX)

find_package(Vulkan 1.3 REQUIRED)

add_executable(cg_fluid_headless
    src/main.cpp
)

add_executable(cg_cpu_flip_benchmark src/cpu_flip_benchmark.cpp)
target_compile_features(cg_cpu_flip_benchmark PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(cg_cpu_flip_benchmark PRIVATE /W4 /permissive-)
else()
    target_compile_options(cg_cpu_flip_benchmark PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Checks the particle-density volume metric on synthetic particle sets.
add_executable(cg_fluid_volume_test tests/fluid_volume_test.cpp)
target_compile_features(cg_fluid_volume_test PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(cg_fluid_volume_test PRIVATE /W4 /permissive-)
else()
    target_compile_options(cg_fluid_volume_test PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Builds the Windows fluid preview using Vulkan dynamic rendering.
if(WIN32)
    # Dear ImGui for the interactive preview's control panel. For an offline
    # build, pass -DFETCHCONTENT_SOURCE_DIR_IMGUI=<path to an imgui checkout>.
    include(FetchContent)
    FetchContent_Declare(imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG v1.93.1
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(imgui)
    add_library(cg_imgui STATIC
        "${imgui_SOURCE_DIR}/imgui.cpp"
        "${imgui_SOURCE_DIR}/imgui_draw.cpp"
        "${imgui_SOURCE_DIR}/imgui_tables.cpp"
        "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
        "${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp"
        "${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp")
    target_include_directories(cg_imgui PUBLIC
        "${imgui_SOURCE_DIR}" "${imgui_SOURCE_DIR}/backends")
    target_compile_definitions(cg_imgui PUBLIC IMGUI_DISABLE_OBSOLETE_FUNCTIONS)
    target_compile_features(cg_imgui PUBLIC cxx_std_20)
    target_link_libraries(cg_imgui PUBLIC Vulkan::Vulkan)

    add_executable(cg_particle_preview src/particle_preview.cpp)
    target_compile_features(cg_particle_preview PRIVATE cxx_std_20)
    target_link_libraries(cg_particle_preview PRIVATE Vulkan::Vulkan cg_imgui user32)
    set(CG_POINT_VERTEX_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/points.vert.spv")
    set(CG_POINT_FRAGMENT_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/points.frag.spv")
    set(CG_SURFACE_VERTEX_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/surface.vert.spv")
    set(CG_SURFACE_FRAGMENT_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/surface.frag.spv")
    foreach(CG_POINT_STAGE IN ITEMS vert frag)
        set(CG_POINT_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/render/points.${CG_POINT_STAGE}")
        set(CG_POINT_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/points.${CG_POINT_STAGE}.spv")
        add_custom_command(
            OUTPUT "${CG_POINT_OUTPUT}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
            COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.3
                    -o "${CG_POINT_OUTPUT}" "${CG_POINT_SOURCE}"
            DEPENDS "${CG_POINT_SOURCE}"
            VERBATIM
        )
    endforeach()
    foreach(CG_SURFACE_STAGE IN ITEMS vert frag)
        set(CG_SURFACE_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/render/surface.${CG_SURFACE_STAGE}")
        set(CG_SURFACE_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/surface.${CG_SURFACE_STAGE}.spv")
        add_custom_command(
            OUTPUT "${CG_SURFACE_OUTPUT}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
            COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.3
                    -o "${CG_SURFACE_OUTPUT}" "${CG_SURFACE_SOURCE}"
            DEPENDS "${CG_SURFACE_SOURCE}"
            VERBATIM
        )
    endforeach()
    set(CG_ENVIRONMENT_VERTEX_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/environment.vert.spv")
    set(CG_ENVIRONMENT_FRAGMENT_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/environment.frag.spv")
    foreach(CG_ENVIRONMENT_STAGE IN ITEMS vert frag)
        set(CG_ENVIRONMENT_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/render/environment.${CG_ENVIRONMENT_STAGE}")
        set(CG_ENVIRONMENT_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/environment.${CG_ENVIRONMENT_STAGE}.spv")
        add_custom_command(
            OUTPUT "${CG_ENVIRONMENT_OUTPUT}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
            COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.3
                    -o "${CG_ENVIRONMENT_OUTPUT}" "${CG_ENVIRONMENT_SOURCE}"
            DEPENDS "${CG_ENVIRONMENT_SOURCE}"
            VERBATIM
        )
    endforeach()
    add_custom_target(cg_point_shaders DEPENDS
        "${CG_POINT_VERTEX_SPV}" "${CG_POINT_FRAGMENT_SPV}"
        "${CG_SURFACE_VERTEX_SPV}" "${CG_SURFACE_FRAGMENT_SPV}"
        "${CG_ENVIRONMENT_VERTEX_SPV}" "${CG_ENVIRONMENT_FRAGMENT_SPV}")
    add_dependencies(cg_particle_preview cg_point_shaders)
    target_compile_definitions(cg_particle_preview PRIVATE
        CG_POINT_VERTEX_SPV="${CG_POINT_VERTEX_SPV}"
        CG_POINT_FRAGMENT_SPV="${CG_POINT_FRAGMENT_SPV}"
        CG_SURFACE_VERTEX_SPV="${CG_SURFACE_VERTEX_SPV}"
        CG_SURFACE_FRAGMENT_SPV="${CG_SURFACE_FRAGMENT_SPV}"
        CG_ENVIRONMENT_VERTEX_SPV="${CG_ENVIRONMENT_VERTEX_SPV}"
        CG_ENVIRONMENT_FRAGMENT_SPV="${CG_ENVIRONMENT_FRAGMENT_SPV}"
    )
    if(MSVC)
        target_compile_options(cg_particle_preview PRIVATE /W4 /permissive-)
    endif()
endif()

target_compile_features(cg_fluid_headless PRIVATE cxx_std_20)
target_link_libraries(cg_fluid_headless PRIVATE Vulkan::Vulkan)

if(NOT Vulkan_GLSLC_EXECUTABLE)
    message(FATAL_ERROR "The Vulkan SDK glslc compiler is required.")
endif()

set(CG_SMOKE_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/compute/vulkan_smoke.comp")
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

# Compiles the particle preview pass and the existing FLIP compute passes.
set(CG_SIMULATION_SHADER_SOURCES
    shaders/compute/particle_advection.comp
    shaders/compute/grid_clear.comp
    shaders/compute/p2g_bin.comp
    shaders/compute/grid_normalize.comp
    shaders/compute/p2g.comp
    shaders/compute/g2p.comp
    shaders/compute/advection.comp
    shaders/compute/divergence.comp
    shaders/compute/pressure_clear.comp
    shaders/compute/pressure_jacobi.comp
    shaders/compute/velocity_projection.comp
    shaders/compute/velocity_extrapolate_layer1.comp
    shaders/compute/velocity_extrapolate_layer2.comp
    shaders/compute/density_rhs.comp
    shaders/compute/density_jacobi.comp
    shaders/compute/density_apply.comp
    shaders/compute/surface_clear.comp
    shaders/compute/surface_splat.comp
    shaders/compute/surface_blur.comp
    shaders/compute/marching_cubes.comp
)
set(CG_SIMULATION_SHADER_OUTPUTS)
foreach(CG_SHADER_SOURCE IN LISTS CG_SIMULATION_SHADER_SOURCES)
    get_filename_component(CG_SHADER_NAME "${CG_SHADER_SOURCE}" NAME)
    set(CG_SHADER_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/${CG_SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT "${CG_SHADER_OUTPUT}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory
                "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND "${Vulkan_GLSLC_EXECUTABLE}"
                --target-env=vulkan1.3
                -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders/include"
                -o "${CG_SHADER_OUTPUT}"
                "${CMAKE_CURRENT_SOURCE_DIR}/${CG_SHADER_SOURCE}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${CG_SHADER_SOURCE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/include/common.glsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/include/obstacles.glsl"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/include/velocity_extrapolate.glsl"
        VERBATIM
    )
    list(APPEND CG_SIMULATION_SHADER_OUTPUTS "${CG_SHADER_OUTPUT}")
endforeach()
add_custom_target(cg_simulation_shaders DEPENDS ${CG_SIMULATION_SHADER_OUTPUTS})
add_dependencies(cg_fluid_headless cg_simulation_shaders)
if(WIN32)
    add_dependencies(cg_particle_preview cg_simulation_shaders)
    target_compile_definitions(cg_particle_preview PRIVATE
        CG_SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}/shaders"
    )
endif()
target_compile_definitions(
    cg_fluid_headless
    PRIVATE
        CG_SMOKE_SHADER_PATH="${CG_SMOKE_SHADER_OUTPUT}"
        CG_PARTICLE_SHADER_PATH="${CMAKE_CURRENT_BINARY_DIR}/shaders/particle_advection.comp.spv"
)

if(MSVC)
    target_compile_options(cg_fluid_headless PRIVATE /W4 /permissive-)
else()
    target_compile_options(cg_fluid_headless PRIVATE -Wall -Wextra -Wpedantic)
endif()
