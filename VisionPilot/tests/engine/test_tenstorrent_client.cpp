// Copyright 2026 The Autoware Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <engine/onnx_engine.hpp>
#include <engine/tenstorrent_client.hpp>
#include <models/inference.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{

void require(bool cond, const std::string & msg)
{
  if (!cond) {
    throw std::runtime_error("Assertion failed: " + msg);
  }
}

class MockTenstorrentServer
{
public:
  explicit MockTenstorrentServer(bool reject_split_inputs = false)
  : reject_split_inputs_(reject_split_inputs)
  {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    require(listen_fd_ >= 0, "socket() failed");

    int opt = 1;
    static_cast<void>(::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)));

    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;

    require(
      ::bind(listen_fd_, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0,
      "bind() failed");
    require(::listen(listen_fd_, 8) == 0, "listen() failed");

    socklen_t len = sizeof(addr);
    require(
      ::getsockname(listen_fd_, reinterpret_cast<struct sockaddr *>(&addr), &len) == 0,
      "getsockname() failed");
    port_ = ::ntohs(addr.sin_port);

    thread_ = std::thread([this]() { serve_loop(); });
  }

  ~MockTenstorrentServer() { stop(); }

  void stop()
  {
    if (running_.exchange(false)) {
      if (listen_fd_ >= 0) {
        static_cast<void>(::shutdown(listen_fd_, SHUT_RDWR));
        static_cast<void>(::close(listen_fd_));
        listen_fd_ = -1;
      }
      if (thread_.joinable()) {
        thread_.join();
      }
    }
  }

  std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }
  int predict_calls() const { return predict_calls_.load(); }
  int last_image_count() const { return last_image_count_.load(); }

private:
  void serve_loop()
  {
    while (running_.load()) {
      const int fd = ::accept(listen_fd_, nullptr, nullptr);
      if (fd < 0) {
        break;
      }
      handle_connection(fd);
      static_cast<void>(::close(fd));
    }
  }

  void handle_connection(int fd)
  {
    std::string raw;
    char buf[4096];
    std::size_t header_end = std::string::npos;
    std::size_t content_length = 0U;

    while (true) {
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) {
        break;
      }
      raw.append(buf, static_cast<std::size_t>(n));
      if (header_end == std::string::npos) {
        header_end = raw.find("\r\n\r\n");
        if (header_end != std::string::npos) {
          const std::string hdrs = raw.substr(0U, header_end);
          const std::size_t cl = hdrs.find("Content-Length:");
          if (cl != std::string::npos) {
            const std::size_t eol = hdrs.find("\r\n", cl);
            content_length = std::stoull(hdrs.substr(cl + 15U, eol - (cl + 15U)));
          }
        }
      }
      if ((header_end != std::string::npos) && (raw.size() >= (header_end + 4U + content_length))) {
        break;
      }
    }

    if (header_end == std::string::npos) {
      return;
    }

    const std::string first_line = raw.substr(0U, raw.find("\r\n"));
    const std::string body = raw.substr(header_end + 4U, content_length);

    int status = 200;
    std::string status_text = "OK";
    nlohmann::json resp;

    if (first_line.rfind("GET /health ", 0U) == 0U) {
      resp = {{"status", "ok"}, {"model", "vision_pilot-p150"}};
    } else if (first_line.rfind("POST /predict ", 0U) == 0U) {
      const auto req = nlohmann::json::parse(body);
      const int n_imgs = static_cast<int>(req["images"].size());
      last_image_count_.store(n_imgs);

      if (reject_split_inputs_ && (n_imgs > 1)) {
        status = 400;
        status_text = "Bad Request";
        resp = {{"detail", "cameras must be exactly ['prev', 'curr']"}};
      } else {
        predict_calls_.fetch_add(1);
        const bool reset = req["stream"].value("reset", false);
        if (reset) {
          stream_frames_ = 0;
        }
        ++stream_frames_;
        const bool ready = stream_frames_ >= 2;

        std::vector<float> xp(64U, 0.5f);
        std::vector<float> hv(64U, 1.0f);
        xp[0] = 0.48f;
        xp[63] = 0.52f;

        nlohmann::json autodrive = {
          {"ready", ready},
          {"dist_normalized", ready ? nlohmann::json(0.8f) : nlohmann::json(nullptr)},
          {"curvature_raw", ready ? nlohmann::json(0.05f) : nlohmann::json(nullptr)},
          {"flag_prob", ready ? nlohmann::json(0.92f) : nlohmann::json(nullptr)},
        };

        resp = {
          {"model", "vision_pilot-p150"},
          {"autosteer", {{"xp", xp}, {"h_vector", hv}}},
          {"autospeed",
           {{"detections",
             {{{"class_id", 1},
               {"score", 0.69f},
               {"class_prob", {0.05f, 0.81f, 0.02f, 0.01f}},
               {"box_xyxy", {450.0f, 200.0f, 570.0f, 340.0f}}}}}}},
          {"autodrive", autodrive},
          {"timing_ms", {{"device", 5.89}, {"total", 8.96}}},
        };
      }
    } else {
      status = 404;
      status_text = "Not Found";
      resp = {{"detail", "not found"}};
    }

    const std::string out_body = resp.dump();
    const std::string out =
      "HTTP/1.1 " + std::to_string(status) + " " + status_text +
      "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(out_body.size()) +
      "\r\nConnection: close\r\n\r\n" + out_body;
    static_cast<void>(::send(fd, out.data(), out.size(), MSG_NOSIGNAL));
  }

  bool reject_split_inputs_ = false;
  int listen_fd_ = -1;
  std::uint16_t port_ = 0U;
  std::atomic<bool> running_{true};
  std::atomic<int> predict_calls_{0};
  std::atomic<int> last_image_count_{0};
  int stream_frames_ = 0;
  std::thread thread_;
};

void test_split_inputs_and_pipeline()
{
  MockTenstorrentServer server(/*reject_split_inputs=*/false);

  visionpilot::engine::Config ecfg;
  ecfg.provider = "tenstorrent";
  ecfg.tt_url = server.url();
  ecfg.tt_timeout_ms = 3000;
  ecfg.tt_stream_id = "unit-test";
  ecfg.tt_image_format = "jpeg";

  visionpilot::engine::TenstorrentClient client(ecfg);
  require(client.health_check(), "health_check() should return true");

  visionpilot::engine::OnnxEngine engine(ecfg);
  visionpilot::models::Config mcfg;
  visionpilot::models::InferencePipeline pipeline(engine, mcfg);

  const cv::Mat warped(512, 1024, CV_8UC3, cv::Scalar(40, 80, 120));
  const cv::Mat resized(512, 1024, CV_8UC3, cv::Scalar(60, 90, 110));

  // Frame 1 primes AutoDrive temporal stream -> nullopt.
  const auto r1 = pipeline.process(warped, resized);
  require(!r1.has_value(), "first frame should return nullopt while priming AutoDrive");
  require(server.last_image_count() == 2, "split [front, warped] inputs should send 2 images");

  // Frame 2 returns full InferenceFrameResult.
  const auto r2 = pipeline.process(warped, resized);
  require(r2.has_value(), "second frame should produce InferenceFrameResult");
  require(r2->auto_drive.valid, "auto_drive output should be valid");
  require(std::fabs(r2->auto_drive.dist_normalized - 0.8f) < 1e-5f, "dist_normalized mismatch");
  require(std::fabs(r2->auto_drive.curvature_raw - 0.05f) < 1e-5f, "curvature_raw mismatch");
  require(std::fabs(r2->auto_drive.flag_prob - 0.92f) < 1e-5f, "flag_prob mismatch");

  require(r2->auto_steer.valid, "auto_steer output should be valid");
  require(std::fabs(r2->auto_steer.xp[0] - 0.48f) < 1e-5f, "xp[0] mismatch");
  require(std::fabs(r2->auto_steer.xp[63] - 0.52f) < 1e-5f, "xp[63] mismatch");

  require(r2->auto_speed.valid, "auto_speed output should be valid");
  require(r2->auto_speed.detections.size() == 1U, "expected 1 detection");
  require(r2->auto_speed.detections[0].class_id == 1, "detection class_id mismatch");
  // Raw class_prob[1] = 0.81 preferred over double-sigmoid score = 0.69.
  require(
    std::fabs(r2->auto_speed.detections[0].score - 0.81f) < 1e-5f,
    "expected raw class_prob[class_id] score");
  require(std::fabs(r2->ad_ms - 5.89) < 1e-3, "device timing_ms mismatch");

  // reset() should re-prime the stream on the next frame.
  pipeline.reset();
  const auto r3 = pipeline.process(warped, resized);
  require(!r3.has_value(), "first frame after reset() should return nullopt");
}

void test_legacy_single_image_fallback()
{
  MockTenstorrentServer server(/*reject_split_inputs=*/true);

  visionpilot::engine::Config ecfg;
  ecfg.provider = "tenstorrent";
  ecfg.tt_url = server.url();
  ecfg.tt_image_format = "png";

  visionpilot::engine::TenstorrentClient client(ecfg);
  const cv::Mat warped(64, 128, CV_8UC3, cv::Scalar(10, 20, 30));
  const cv::Mat resized(64, 128, CV_8UC3, cv::Scalar(30, 20, 10));

  const auto f1 = client.infer(warped, resized, true);
  require(!f1.auto_drive.ready, "frame 1 should not be ready");
  require(server.last_image_count() == 1, "should have fallen back to 1 image");

  const auto f2 = client.infer(warped, resized, false);
  require(f2.auto_drive.ready && f2.auto_drive.valid, "frame 2 should succeed via fallback");
  require(server.predict_calls() == 2, "subsequent frames should not retry 2-image request");
}

}  // namespace

int main()
{
  try {
    test_split_inputs_and_pipeline();
    test_legacy_single_image_fallback();
    std::cout << "[test_tenstorrent_client] ALL PASSED\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "[test_tenstorrent_client] FAILED: " << e.what() << "\n";
    return 1;
  }
}
