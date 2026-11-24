#include <engine/onnx_engine.hpp>

#include <cstdlib>
#include <iostream>
#include <stdexcept>

int main()
{
    const char* model_path =
        std::getenv("VISIONPILOT_QNN_TEST_MODEL");

    if (model_path == nullptr || *model_path == '\0')
    {
        std::cout
            << "Skipping QNN smoke test: "
            << "VISIONPILOT_QNN_TEST_MODEL is not set\n";
        return 77;
    }

    visionpilot::engine::Config config;
    config.provider = "qnn";

    visionpilot::engine::OnnxEngine engine(config);
    auto session = engine.create_session(model_path);

    if (!session)
        throw std::runtime_error("QNN session was not created");

    if (session->GetInputCount() == 0 ||
        session->GetOutputCount() == 0)
    {
        throw std::runtime_error(
            "QNN session has no inputs or outputs");
    }

    std::cout
        << "QNN session created: inputs="
        << session->GetInputCount()
        << " outputs="
        << session->GetOutputCount()
        << '\n';

    return 0;
}
