cmake_minimum_required(VERSION 3.22.1)

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp REQUIRED)

add_library(engine
    src/onnx_engine.cpp
    src/tenstorrent_client.cpp
)

target_include_directories(engine
    PUBLIC
        include
    PRIVATE
        ${NLOHMANN_JSON_INCLUDE_DIR}
)

target_link_libraries(engine
    PUBLIC
        logging
        onnxruntime::onnxruntime
        opencv_core
    PRIVATE
        opencv_imgcodecs
)

target_compile_features(engine PUBLIC cxx_std_17)
