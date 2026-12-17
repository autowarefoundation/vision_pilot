cmake_minimum_required(VERSION 3.22.1)

add_library(vehicle_interface
        src/can_interface.cpp
        src/file_interface.cpp
        src/config.cpp
)

target_include_directories(vehicle_interface
        PUBLIC
        include
)

target_link_libraries(vehicle_interface
        PUBLIC
        config
)