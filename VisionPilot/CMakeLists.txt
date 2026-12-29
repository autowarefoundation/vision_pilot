cmake_minimum_required(VERSION 3.22.1)

project(VisionPilot VERSION 1.3 LANGUAGES CXX)

# An unset build type is not a neutral default: CMake then passes no -O flag at
# all, so the binary is built -O0. That is what shipped, and it cost real
# latency -- the per-frame input tensor conversion ran as scalar code with a
# division per element, 14.4 ms per 1024x512 image on a Cortex-A720 instead of
# 0.6 ms once vectorised. Pick Release for anyone who did not ask for something
# else. Release is -O3, which matters: at -O2 that conversion stays entirely
# scalar.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING
        "Build type (Debug, Release, RelWithDebInfo, MinSizeRel)" FORCE)
endif()
set_property(CACHE CMAKE_BUILD_TYPE PROPERTY
        STRINGS Debug Release RelWithDebInfo MinSizeRel)
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Put all executables in build/
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Testing (default OFF; users can override with -DBUILD_TESTING=ON)
#set(BUILD_TESTING OFF CACHE BOOL "Build the testing tree")

# GPU support
option(GPU "Enable GPU support" ON)

# colcon sets the COLCON environment variable. A colcon build is a ROS 2 build:
# it turns on the ROS 2 interface and uses the Eigen that rosdep installs
# (libeigen3-dev). A plain CMake build keeps the ROS 2 interface off and
# downloads Eigen 5.0.0.
if(DEFINED ENV{COLCON})
    set(COLCON_BUILD ON)
else()
    set(COLCON_BUILD OFF)
endif()

# ROS 2 packages
option(ENABLE_ROS2_INTERFACE "Enable ROS 2 support" ${COLCON_BUILD})
message(STATUS "ROS 2 interface: ${ENABLE_ROS2_INTERFACE}")

# Eigen
option(USE_SYSTEM_EIGEN "Use the installed Eigen instead of downloading Eigen 5.0.0" ${COLCON_BUILD})
message(STATUS "System Eigen: ${USE_SYSTEM_EIGEN}")

# Build testing code
option(BUILD_TESTING "Build the testing tree" OFF)

# Rerun C++ SDK
# Disabled by default
# Resolved either from a local checkout pointed to by RERUN_SDK_ROOT (env or cache var),
# or downloaded via FetchContent.
option(ENABLE_RERUN "Log directly to a Rerun .rrd via the Rerun C++ SDK" OFF)

set(Python3_EXECUTABLE /usr/bin/python3 CACHE FILEPATH "" FORCE)
find_package(Python3 REQUIRED)

add_custom_target(generate_config ALL
        COMMAND Python3::Interpreter
        ${CMAKE_SOURCE_DIR}/scripts/find_homography_C_matrix.py
        --output ${CMAKE_BINARY_DIR}/config/homography_C_matrix.yaml
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/scripts
)

# ONNX Runtime: pass -DONNXRUNTIME_ROOT=<path>, for example for a GPU build.
# Without it, the CPU build from the onnxruntime_vendor ROS package is used.
option(ONNXRUNTIME_SYSTEM
       "Use the system-installed ONNX Runtime RPM"
       OFF)

if(ONNXRUNTIME_ROOT AND ONNXRUNTIME_SYSTEM)
    message(FATAL_ERROR
            "ONNXRUNTIME_ROOT and ONNXRUNTIME_SYSTEM cannot both be set")
elseif(ONNXRUNTIME_ROOT)
    get_filename_component(ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
    add_library(onnxruntime::onnxruntime SHARED IMPORTED)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
            IMPORTED_LOCATION ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so
            INTERFACE_INCLUDE_DIRECTORIES ${ONNXRUNTIME_ROOT}/include
    )
elseif(ONNXRUNTIME_SYSTEM)
    find_library(ONNXRUNTIME_LIBRARY
            NAMES onnxruntime
            PATHS /usr/lib64
            REQUIRED)
    find_path(ONNXRUNTIME_INCLUDE_DIR
            NAMES onnxruntime_cxx_api.h
            PATHS /usr/include/onnxruntime
            REQUIRED)
    add_library(onnxruntime::onnxruntime SHARED IMPORTED)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
            IMPORTED_LOCATION ${ONNXRUNTIME_LIBRARY}
            INTERFACE_INCLUDE_DIRECTORIES ${ONNXRUNTIME_INCLUDE_DIR}
    )
else()
    find_package(onnxruntime_vendor QUIET)
    if(NOT onnxruntime_vendor_FOUND)
        message(FATAL_ERROR
            "ONNX Runtime not found. Pass -DONNXRUNTIME_ROOT=<path/to/onnxruntime>, "
            "-DONNXRUNTIME_SYSTEM=ON, "
            "or build in a ROS 2 environment that has the onnxruntime_vendor package.")
    endif()
    message(STATUS "ONNX Runtime: CPU build from onnxruntime_vendor (${onnxruntime_vendor_DIR})")
endif()

# Modules
add_subdirectory(modules/logging)

add_subdirectory(modules/config)

add_subdirectory(modules/common)

add_subdirectory(modules/sensing/image_preprocessing)

if(ENABLE_ROS2_INTERFACE)
    add_subdirectory(modules/middleware_interfaces/ros2_interface/camera_ros2_interface)
    add_subdirectory(modules/middleware_interfaces/ros2_interface/vehicle_ros2_interface)
endif()

add_subdirectory(modules/engine)
add_subdirectory(modules/models)

add_subdirectory(modules/safety_guardian/fusion)   # tracking is embedded inside fusion
add_subdirectory(modules/safety_guardian/planning)

add_subdirectory(modules/sensing/vehicle_interface)
add_subdirectory(modules/sensing/camera_interface)

add_subdirectory(modules/visualization)

# Tests
if(BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()

# config
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/config
        DESTINATION ${CMAKE_CURRENT_BINARY_DIR})

# App
add_subdirectory(app)

set(CPACK_PACKAGE_VENDOR       "Autoware Foundation")
set(CPACK_PACKAGE_CONTACT      "zain.khawaja@autoware.org, atanasko.mitrev@autoware.org, pranav.doma@autoware.org, tran.huy@autoware.org")
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "${CPACK_PACKAGE_CONTACT}")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "VisionPilot 1.0")

set(CPACK_DEBIAN_PACKAGE_DEPENDS
        "libopencv-dev,
        libgstreamer1.0-0,
        libgstreamer-plugins-base1.0-0,
        libgstreamer-plugins-bad1.0-0,
        libnice10,
        gstreamer1.0-nice,
        libsrtp2-1,
        coinor-libipopt-dev,
        liblapack3,
        libblas3"
)

if(GPU)
    set(APPEND CPACK_DEBIAN_PACKAGE_DEPENDS
        "cuda-toolkit-13-5,
        libcudnn9-cuda-13,
        libcublas-13-5,
        cuda-cudart-13-5,
        libnvinfer10,
        libnvinfer-plugin10,
        libnvonnxparsers10,
        nvidia-open"
    )
endif()

# Architecture
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(ARCH_NAME "x86_64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(ARCH_NAME "arm64")
else()
    set(ARCH_NAME "${CMAKE_SYSTEM_PROCESSOR}")
endif()

# GPU/CPU support
if(GPU)
    set(PKG_SUFFIX "_gpu")
else()
    set(PKG_SUFFIX "_cpu")
endif()

set(CPACK_PACKAGE_NAME "VisionPilot")
set(CPACK_SYSTEM_NAME "${ARCH_NAME}${PKG_SUFFIX}")
set(CPACK_GENERATOR   "DEB")

include(CPack)
