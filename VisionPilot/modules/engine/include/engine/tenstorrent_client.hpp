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

#ifndef ENGINE__TENSTORRENT_CLIENT_HPP_
#define ENGINE__TENSTORRENT_CLIENT_HPP_

#include <engine/onnx_engine.hpp>
#include <opencv2/core.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace visionpilot::engine
{

struct TenstorrentDetection
{
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float score = 0.0f;
  std::int32_t class_id = 0;
};

struct TenstorrentSteerResult
{
  std::array<float, 64> xp{};
  std::array<float, 64> h_vector{};
  bool valid = false;
};

struct TenstorrentSpeedResult
{
  std::vector<TenstorrentDetection> detections;
  bool valid = false;
};

struct TenstorrentDriveResult
{
  float dist_normalized = 0.0f;
  float curvature_raw = 0.0f;
  float flag_prob = 0.0f;
  bool ready = false;
  bool valid = false;
};

struct TenstorrentFrameResult
{
  TenstorrentDriveResult auto_drive;
  TenstorrentSteerResult auto_steer;
  TenstorrentSpeedResult auto_speed;
  double device_ms = 0.0;
  double total_ms = 0.0;
};

// Lightweight HTTP/1.1 client for the Tenstorrent Blackhole VisionPilot serving
// backend (`tt serve changh95/vision_pilot-p150` or `VisionPilot/backends/tenstorrent`).
// Runs all three networks (AutoSteer + AutoSpeed + AutoDrive) in a single traced
// device replay and maps responses into native VisionPilot output structs.
class TenstorrentClient
{
public:
  explicit TenstorrentClient(const Config & cfg);

  // Query GET /health and return true when the server reports status == "ok".
  bool health_check() const;

  // Run one frame on the Tenstorrent backend.
  //   warped  : 1024x512 BEV image for AutoDrive
  //   resized : 1024x512 resized front image for AutoSteer + AutoSpeed
  //             (if empty, warped is used for all three networks)
  //   reset   : reset the server-side AutoDrive temporal stream state
  TenstorrentFrameResult infer(const cv::Mat & warped, const cv::Mat & resized, bool reset);

  const std::string & url() const & { return url_; }
  const std::string & url() const && = delete;

private:
  struct HttpResponse
  {
    int status_code = 0;
    std::string body;
  };

  HttpResponse request(
    const std::string & method, const std::string & path, const std::string & body) const;

  std::string encode_image_b64(const cv::Mat & image) const;

  std::string url_;
  std::string host_;
  std::uint16_t port_ = 20000;
  std::string base_path_;
  std::int32_t timeout_ms_ = 5000;
  std::string stream_id_ = "visionpilot";
  std::string image_format_ = "jpeg";
  bool supports_split_inputs_ = true;
};

}  // namespace visionpilot::engine

#endif  // ENGINE__TENSTORRENT_CLIENT_HPP_
