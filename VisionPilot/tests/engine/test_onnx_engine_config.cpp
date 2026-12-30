#include <engine/onnx_engine.hpp>

#include <cassert>

int main()
{
    visionpilot::engine::Config config;
    config.provider = "qnn";
    config.model_dir = "/models";
    config.qnn_backend_path = "/opt/onnxruntime-qnn/libQnnHtp.so";
    config.qnn_soc_model = "52";
    config.qnn_htp_performance_mode = "burst";

    visionpilot::engine::OnnxEngine engine(config);
    const auto& actual = engine.config();

    assert(actual.provider == "qnn");
    assert(actual.model_dir == "/models");
    assert(actual.qnn_backend_path ==
           "/opt/onnxruntime-qnn/libQnnHtp.so");
    assert(actual.qnn_soc_model == "52");
    assert(actual.qnn_htp_performance_mode == "burst");

    return 0;
}
