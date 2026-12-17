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

#include <engine/tenstorrent_client.hpp>
#include <logging/logger.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace visionpilot::engine
{

namespace
{

constexpr std::uint16_t kDefaultHttpPort = 80U;
constexpr std::int32_t kDefaultJpegQuality = 95;
constexpr std::size_t kRecvChunkBytes = 16384U;

class ScopedFd
{
public:
  explicit ScopedFd(int fd) : fd_(fd) {}
  ~ScopedFd()
  {
    if (fd_ >= 0) {
      static_cast<void>(::close(fd_));
    }
  }

  ScopedFd(const ScopedFd &) = delete;
  ScopedFd & operator=(const ScopedFd &) = delete;

  int get() const { return fd_; }

private:
  int fd_ = -1;
};

std::string to_lower_ascii(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

std::string base64_encode(const std::vector<std::uint8_t> & bytes)
{
  static constexpr char kAlphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

  std::string out;
  out.reserve(((bytes.size() + 2U) / 3U) * 4U);

  std::size_t i = 0U;
  while (i < bytes.size()) {
    const std::uint32_t b0 = bytes[i];
    const std::uint32_t b1 = ((i + 1U) < bytes.size()) ? bytes[i + 1U] : 0U;
    const std::uint32_t b2 = ((i + 2U) < bytes.size()) ? bytes[i + 2U] : 0U;
    const std::uint32_t triple = (b0 << 16U) | (b1 << 8U) | b2;

    out.push_back(kAlphabet[(triple >> 18U) & 0x3FU]);
    out.push_back(kAlphabet[(triple >> 12U) & 0x3FU]);
    out.push_back(((i + 1U) < bytes.size()) ? kAlphabet[(triple >> 6U) & 0x3FU] : '=');
    out.push_back(((i + 2U) < bytes.size()) ? kAlphabet[triple & 0x3FU] : '=');
    i += 3U;
  }
  return out;
}

void parse_http_url(
  const std::string & url, std::string & host, std::uint16_t & port, std::string & base_path)
{
  const std::string scheme = "http://";
  if (url.rfind(scheme, 0U) != 0U) {
    throw std::runtime_error("[TenstorrentClient] URL must start with 'http://': " + url);
  }

  std::string rest = url.substr(scheme.size());
  std::string authority = rest;
  base_path.clear();

  const std::size_t slash = rest.find('/');
  if (slash != std::string::npos) {
    authority = rest.substr(0U, slash);
    base_path = rest.substr(slash);
    while (!base_path.empty() && base_path.back() == '/') {
      base_path.pop_back();
    }
  }

  if (authority.empty()) {
    throw std::runtime_error("[TenstorrentClient] Missing host in URL: " + url);
  }

  port = kDefaultHttpPort;
  if (authority.front() == '[') {
    const std::size_t close_bracket = authority.find(']');
    if (close_bracket == std::string::npos) {
      throw std::runtime_error("[TenstorrentClient] Invalid IPv6 host in URL: " + url);
    }
    host = authority.substr(1U, close_bracket - 1U);
    if ((close_bracket + 1U) < authority.size()) {
      if (authority[close_bracket + 1U] != ':') {
        throw std::runtime_error("[TenstorrentClient] Invalid port syntax in URL: " + url);
      }
      const int parsed = std::stoi(authority.substr(close_bracket + 2U));
      if ((parsed <= 0) || (parsed > 65535)) {
        throw std::runtime_error("[TenstorrentClient] Port out of range in URL: " + url);
      }
      port = static_cast<std::uint16_t>(parsed);
    }
  } else {
    const std::size_t colon = authority.rfind(':');
    if (colon != std::string::npos) {
      host = authority.substr(0U, colon);
      const int parsed = std::stoi(authority.substr(colon + 1U));
      if ((parsed <= 0) || (parsed > 65535)) {
        throw std::runtime_error("[TenstorrentClient] Port out of range in URL: " + url);
      }
      port = static_cast<std::uint16_t>(parsed);
    } else {
      host = authority;
    }
  }

  if (host.empty()) {
    throw std::runtime_error("[TenstorrentClient] Empty host in URL: " + url);
  }
}

std::string decode_chunked_body(const std::string & raw)
{
  std::string out;
  std::size_t pos = 0U;
  while (pos < raw.size()) {
    const std::size_t line_end = raw.find("\r\n", pos);
    if (line_end == std::string::npos) {
      break;
    }
    std::string size_str = raw.substr(pos, line_end - pos);
    const std::size_t semi = size_str.find(';');
    if (semi != std::string::npos) {
      size_str = size_str.substr(0U, semi);
    }
    const std::size_t chunk_size = std::stoull(size_str, nullptr, 16);
    pos = line_end + 2U;
    if (chunk_size == 0U) {
      break;
    }
    if ((pos + chunk_size) > raw.size()) {
      throw std::runtime_error("[TenstorrentClient] Truncated chunked HTTP response");
    }
    out.append(raw, pos, chunk_size);
    pos += chunk_size;
    if (((pos + 2U) <= raw.size()) && (raw.compare(pos, 2U, "\r\n") == 0)) {
      pos += 2U;
    }
  }
  return out;
}

TenstorrentFrameResult parse_predict_response(const std::string & body)
{
  const nlohmann::json j = nlohmann::json::parse(body);
  TenstorrentFrameResult res;

  if (j.contains("timing_ms") && j["timing_ms"].is_object()) {
    const auto & tm = j["timing_ms"];
    if (tm.contains("device") && tm["device"].is_number()) {
      res.device_ms = tm["device"].get<double>();
    } else if (tm.contains("model_call") && tm["model_call"].is_number()) {
      res.device_ms = tm["model_call"].get<double>();
    }
    if (tm.contains("total") && tm["total"].is_number()) {
      res.total_ms = tm["total"].get<double>();
    }
  }

  if (j.contains("autosteer") && j["autosteer"].is_object()) {
    const auto & as = j["autosteer"];
    if (
      as.contains("xp") && as["xp"].is_array() && as.contains("h_vector") &&
      as["h_vector"].is_array() && (as["xp"].size() >= 64U) && (as["h_vector"].size() >= 64U)) {
      for (std::size_t i = 0U; i < 64U; ++i) {
        res.auto_steer.xp[i] = as["xp"][i].get<float>();
        res.auto_steer.h_vector[i] = as["h_vector"][i].get<float>();
      }
      res.auto_steer.valid = true;
    }
  }

  if (j.contains("autospeed") && j["autospeed"].is_object()) {
    const auto & asp = j["autospeed"];
    if (asp.contains("detections") && asp["detections"].is_array()) {
      res.auto_speed.detections.reserve(asp["detections"].size());
      for (const auto & item : asp["detections"]) {
        if (
          !item.is_object() || !item.contains("box_xyxy") || !item["box_xyxy"].is_array() ||
          (item["box_xyxy"].size() < 4U)) {
          continue;
        }
        TenstorrentDetection det;
        det.x1 = item["box_xyxy"][0].get<float>();
        det.y1 = item["box_xyxy"][1].get<float>();
        det.x2 = item["box_xyxy"][2].get<float>();
        det.y2 = item["box_xyxy"][3].get<float>();
        det.class_id = item.value("class_id", static_cast<std::int32_t>(0));

        // Prefer raw single-sigmoid class probability (`class_prob[class_id]`)
        // to match VisionPilot's AutoSpeed post-processing (PR #498).
        bool got_raw_prob = false;
        if (item.contains("class_prob") && item["class_prob"].is_array() && (det.class_id >= 0)) {
          const std::size_t cid = static_cast<std::size_t>(det.class_id);
          if (cid < item["class_prob"].size()) {
            det.score = item["class_prob"][cid].get<float>();
            got_raw_prob = true;
          }
        }
        if (!got_raw_prob) {
          det.score = item.value("score", 0.0f);
        }
        res.auto_speed.detections.push_back(det);
      }
      res.auto_speed.valid = true;
    }
  }

  if (j.contains("autodrive") && j["autodrive"].is_object()) {
    const auto & ad = j["autodrive"];
    res.auto_drive.ready = ad.value("ready", false);
    if (
      res.auto_drive.ready && ad.contains("dist_normalized") && !ad["dist_normalized"].is_null() &&
      ad.contains("curvature_raw") && !ad["curvature_raw"].is_null() && ad.contains("flag_prob") &&
      !ad["flag_prob"].is_null()) {
      res.auto_drive.dist_normalized = ad["dist_normalized"].get<float>();
      res.auto_drive.curvature_raw = ad["curvature_raw"].get<float>();
      res.auto_drive.flag_prob = ad["flag_prob"].get<float>();
      res.auto_drive.valid = true;
    }
  }

  return res;
}

}  // namespace

TenstorrentClient::TenstorrentClient(const Config & cfg)
: url_(cfg.tt_url),
  timeout_ms_(std::max(cfg.tt_timeout_ms, 100)),
  stream_id_(cfg.tt_stream_id.empty() ? "visionpilot" : cfg.tt_stream_id),
  image_format_(to_lower_ascii(cfg.tt_image_format.empty() ? "jpeg" : cfg.tt_image_format))
{
  if ((image_format_ != "jpeg") && (image_format_ != "jpg") && (image_format_ != "png")) {
    throw std::runtime_error(
      "[TenstorrentClient] Unsupported tt_image_format '" + image_format_ +
      "'. Expected 'jpeg' or 'png'");
  }
  if (image_format_ == "jpg") {
    image_format_ = "jpeg";
  }

  parse_http_url(url_, host_, port_, base_path_);
  logging::info(
    "[TenstorrentClient] Connected endpoint {}:{} (base_path='{}', stream='{}', format={})",
    host_.c_str(), static_cast<int>(port_), base_path_.c_str(), stream_id_.c_str(),
    image_format_.c_str());
}

bool TenstorrentClient::health_check() const
{
  try {
    const HttpResponse resp = request("GET", base_path_ + "/health", "");
    if (resp.status_code != 200) {
      return false;
    }
    const nlohmann::json j = nlohmann::json::parse(resp.body);
    return j.value("status", "") == "ok";
  } catch (const std::exception &) {
    return false;
  }
}

std::string TenstorrentClient::encode_image_b64(const cv::Mat & image) const
{
  if (image.empty()) {
    throw std::runtime_error("[TenstorrentClient] Cannot encode empty image");
  }
  std::vector<std::uint8_t> buf;
  bool ok = false;
  if (image_format_ == "png") {
    ok = cv::imencode(".png", image, buf);
  } else {
    const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, kDefaultJpegQuality};
    ok = cv::imencode(".jpg", image, buf, params);
  }
  if (!ok || buf.empty()) {
    throw std::runtime_error("[TenstorrentClient] OpenCV failed to encode image");
  }
  return base64_encode(buf);
}

TenstorrentFrameResult TenstorrentClient::infer(
  const cv::Mat & warped, const cv::Mat & resized, bool reset)
{
  const bool have_split = !resized.empty() && !warped.empty();
  const std::string predict_path = base_path_ + "/predict";

  if (have_split && supports_split_inputs_) {
    nlohmann::json payload = {
      {"images",
       {
         {{"camera", "front"}, {"format", image_format_}, {"data", encode_image_b64(resized)}},
         {{"camera", "warped"}, {"format", image_format_}, {"data", encode_image_b64(warped)}},
       }},
      {"stream", {{"id", stream_id_}, {"reset", reset}}},
    };
    const HttpResponse resp = request("POST", predict_path, payload.dump());
    if (resp.status_code == 200) {
      return parse_predict_response(resp.body);
    }
    if (resp.status_code == 400) {
      logging::info(
        "[TenstorrentClient] Server rejected split [front, warped] input (HTTP 400); "
        "falling back to single-image stream mode");
      supports_split_inputs_ = false;
    } else {
      throw std::runtime_error(
        "[TenstorrentClient] POST /predict failed with HTTP " + std::to_string(resp.status_code) +
        ": " + resp.body);
    }
  }

  const cv::Mat & single_frame = !resized.empty() ? resized : warped;
  nlohmann::json payload = {
    {"images",
     {
       {{"camera", "front"}, {"format", image_format_}, {"data", encode_image_b64(single_frame)}},
     }},
    {"stream", {{"id", stream_id_}, {"reset", reset}}},
  };
  const HttpResponse resp = request("POST", predict_path, payload.dump());
  if (resp.status_code != 200) {
    throw std::runtime_error(
      "[TenstorrentClient] POST /predict failed with HTTP " + std::to_string(resp.status_code) +
      ": " + resp.body);
  }
  return parse_predict_response(resp.body);
}

TenstorrentClient::HttpResponse TenstorrentClient::request(
  const std::string & method, const std::string & path, const std::string & body) const
{
  struct addrinfo hints;
  std::memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;

  const std::string port_str = std::to_string(port_);
  struct addrinfo * addrs = nullptr;
  const int gai_rc = ::getaddrinfo(host_.c_str(), port_str.c_str(), &hints, &addrs);
  if ((gai_rc != 0) || (addrs == nullptr)) {
    throw std::runtime_error(
      "[TenstorrentClient] Failed to resolve " + host_ + ":" + port_str + ": " +
      ::gai_strerror(gai_rc));
  }

  int raw_fd = -1;
  int last_errno = 0;
  for (struct addrinfo * cur = addrs; cur != nullptr; cur = cur->ai_next) {
    raw_fd = ::socket(cur->ai_family, cur->ai_socktype, cur->ai_protocol);
    if (raw_fd < 0) {
      last_errno = errno;
      continue;
    }

    struct timeval tv;
    tv.tv_sec = timeout_ms_ / 1000;
    tv.tv_usec = (timeout_ms_ % 1000) * 1000;
    static_cast<void>(::setsockopt(raw_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)));
    static_cast<void>(::setsockopt(raw_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)));

    if (::connect(raw_fd, cur->ai_addr, cur->ai_addrlen) == 0) {
      break;
    }
    last_errno = errno;
    static_cast<void>(::close(raw_fd));
    raw_fd = -1;
  }
  ::freeaddrinfo(addrs);

  if (raw_fd < 0) {
    throw std::runtime_error(
      "[TenstorrentClient] Failed to connect to " + host_ + ":" + port_str + ": " +
      std::strerror(last_errno));
  }
  const ScopedFd sock(raw_fd);

  std::string req;
  req.reserve(body.size() + 256U);
  req += method + " " + path + " HTTP/1.1\r\n";
  req += "Host: " + host_ + ":" + port_str + "\r\n";
  req += "Accept: application/json\r\n";
  if (!body.empty()) {
    req += "Content-Type: application/json\r\n";
    req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  }
  req += "Connection: close\r\n\r\n";
  req += body;

  std::size_t sent = 0U;
  while (sent < req.size()) {
    const ssize_t n = ::send(sock.get(), req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::runtime_error(
        "[TenstorrentClient] Socket send failed: " + std::string(std::strerror(errno)));
    }
    sent += static_cast<std::size_t>(n);
  }

  std::string raw_resp;
  std::array<char, kRecvChunkBytes> chunk{};
  while (true) {
    const ssize_t n = ::recv(sock.get(), chunk.data(), chunk.size(), 0);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::runtime_error(
        "[TenstorrentClient] Socket recv failed: " + std::string(std::strerror(errno)));
    }
    if (n == 0) {
      break;
    }
    raw_resp.append(chunk.data(), static_cast<std::size_t>(n));
  }

  const std::size_t header_end = raw_resp.find("\r\n\r\n");
  if (header_end == std::string::npos) {
    throw std::runtime_error(
      "[TenstorrentClient] Malformed HTTP response (missing header terminator)");
  }

  const std::string header_block = raw_resp.substr(0U, header_end);
  const std::size_t first_crlf = header_block.find("\r\n");
  const std::string status_line =
    (first_crlf == std::string::npos) ? header_block : header_block.substr(0U, first_crlf);

  const std::size_t sp1 = status_line.find(' ');
  if (sp1 == std::string::npos) {
    throw std::runtime_error("[TenstorrentClient] Malformed HTTP status line: " + status_line);
  }
  const std::size_t sp2 = status_line.find(' ', sp1 + 1U);
  const std::string code_str = (sp2 == std::string::npos)
                                 ? status_line.substr(sp1 + 1U)
                                 : status_line.substr(sp1 + 1U, sp2 - sp1 - 1U);

  HttpResponse out;
  out.status_code = std::stoi(code_str);
  out.body = raw_resp.substr(header_end + 4U);

  const std::string headers_lower = to_lower_ascii(header_block);
  if (headers_lower.find("transfer-encoding: chunked") != std::string::npos) {
    out.body = decode_chunked_body(out.body);
  }
  return out;
}

}  // namespace visionpilot::engine
