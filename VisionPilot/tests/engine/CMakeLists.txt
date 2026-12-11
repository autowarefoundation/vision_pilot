find_package(OpenCV REQUIRED COMPONENTS core)
find_package(Threads REQUIRED)
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp REQUIRED)

add_executable(test_tenstorrent_client
    test_tenstorrent_client.cpp
)

target_include_directories(test_tenstorrent_client
    PRIVATE
        ${NLOHMANN_JSON_INCLUDE_DIR}
)

target_link_libraries(test_tenstorrent_client
    PRIVATE
        engine
        models
        opencv_core
        Threads::Threads
)

add_test(NAME test_tenstorrent_client COMMAND test_tenstorrent_client)
