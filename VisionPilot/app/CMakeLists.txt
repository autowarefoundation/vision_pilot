# cspell:ignore RUNPATH dtags gdal miniforge shlib
add_executable(VisionPilot
        vision_pilot.cpp
)

target_compile_definitions(VisionPilot PRIVATE BUILD_TESTING=$<BOOL:${BUILD_TESTING}>)
target_compile_definitions(VisionPilot PRIVATE ENABLE_ROS2_INTERFACE=$<BOOL:${ENABLE_ROS2_INTERFACE}>)

set_target_properties(VisionPilot PROPERTIES
        INSTALL_RPATH "/usr/share/visionpilot/onnxruntime/lib"
        BUILD_WITH_INSTALL_RPATH FALSE
)

if(ONNXRUNTIME_ROOT)
    set_target_properties(VisionPilot PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")
    # Write DT_RPATH, not DT_RUNPATH. The loader reads DT_RPATH before
    # LD_LIBRARY_PATH. In a sourced ROS 2 shell, onnxruntime_vendor puts its own
    # ONNX Runtime library on LD_LIBRARY_PATH. With DT_RUNPATH, that library
    # replaces the ONNX Runtime from ONNXRUNTIME_ROOT, and VisionPilot stops at
    # start with "version `VERS_<x.y.z>' not found".
    target_link_options(VisionPilot PRIVATE "LINKER:--disable-new-dtags")
elseif(ONNXRUNTIME_SYSTEM)
    set_target_properties(VisionPilot PROPERTIES
            INSTALL_RPATH "/usr/lib64"
    )
endif()

add_dependencies(VisionPilot generate_config)

if (ENABLE_ROS2_INTERFACE)
    find_package(rclcpp REQUIRED)
    find_package(std_msgs REQUIRED)

    target_link_libraries(VisionPilot PUBLIC rclcpp::rclcpp)
    target_link_libraries(VisionPilot PRIVATE camera_ros2_interface vehicle_ros2_interface)
endif ()

target_link_libraries(VisionPilot
    PRIVATE
    config               # visionpilot::config::Config
    logging          # VP_INFO / VP_WARN / VP_ERROR
    common           # Common module
    engine           # OnnxEngine
    models           # AutoDrive, AutoSteer, AutoSpeed
    fusion           # LongitudinalFusion, LateralFusion
    planning         # Planner
    vehicle_interface
    camera_interface
    image_preprocessing
    visualization
)

# Suppress unresolved-symbol errors from system shared libs (gdal→curl, ICU from miniforge3)
# that are pulled in transitively by opencv_viz; we never use viz ourselves.
target_link_options(VisionPilot PRIVATE -Wl,--allow-shlib-undefined)

# Installation rules
install(TARGETS VisionPilot
        RUNTIME DESTINATION bin
)

set(VISIONPILOT_CONF_FILES
        ${CMAKE_SOURCE_DIR}/config/H.yaml
        ${CMAKE_BINARY_DIR}/config/homography_C_matrix.yaml
        ${CMAKE_SOURCE_DIR}/config/vision_pilot.conf
        ${CMAKE_SOURCE_DIR}/config/vision_pilot_test.conf
)

if(ENABLE_ROS2_INTERFACE)
    list(APPEND VISIONPILOT_CONF_FILES
            ${CMAKE_SOURCE_DIR}/config/vision_pilot_ros2.conf
    )
endif()

install(FILES ${VISIONPILOT_CONF_FILES}
        DESTINATION share/visionpilot/config/
)

install(DIRECTORY "${CMAKE_SOURCE_DIR}/assets/icons/"
        DESTINATION "share/visionpilot/assets/icons"
)

install(DIRECTORY "${CMAKE_SOURCE_DIR}/modules/models/weights/"
        DESTINATION "share/visionpilot/modules/models/weights"
        FILES_MATCHING
        PATTERN "*.onnx"
        PATTERN "trt_cache" EXCLUDE
)

if(ONNXRUNTIME_ROOT)
    install(DIRECTORY "${ONNXRUNTIME_ROOT}/"
            DESTINATION "share/visionpilot/onnxruntime"
    )
endif()
