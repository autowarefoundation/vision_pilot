cmake_minimum_required(VERSION 3.22.1)

find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)

add_library(camera_ros2_interface
        src/camera_ros2_interface.cpp
)

target_include_directories(camera_ros2_interface
        PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(camera_ros2_interface
        PUBLIC
        camera_interface
        logging
        rclcpp::rclcpp
        ${sensor_msgs_LIBRARIES}
        cv_bridge::cv_bridge
        ${OpenCV_LIBRARIES}
)

target_compile_features(camera_ros2_interface PUBLIC cxx_std_17)
