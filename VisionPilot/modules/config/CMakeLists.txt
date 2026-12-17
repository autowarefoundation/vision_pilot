cmake_minimum_required(VERSION 3.22.1)

# visionpilot::config::Config: file loading and typed access (std-only)
add_library(config
    src/config.cpp
)

target_include_directories(config
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if (ENABLE_ROS2_INTERFACE)
    target_compile_definitions(config PRIVATE ENABLE_ROS2_INTERFACE)
endif()

target_compile_features(config PUBLIC cxx_std_17)
