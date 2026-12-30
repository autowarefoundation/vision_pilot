add_executable(test_onnx_engine_config
    test_onnx_engine_config.cpp
)

target_link_libraries(test_onnx_engine_config
    PRIVATE
    engine
)

add_test(
    NAME onnx_engine_config
    COMMAND test_onnx_engine_config
)

add_executable(test_qnn_session
    test_qnn_session.cpp
)

target_link_libraries(test_qnn_session
    PRIVATE
    engine
)

add_test(
    NAME qnn_session
    COMMAND test_qnn_session
)

set_tests_properties(qnn_session
    PROPERTIES
    SKIP_RETURN_CODE 77
)
