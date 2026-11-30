/**
 * @file zmq_token_subscriber.hpp
 * @brief Subscribe to a 64-float inference token on a dedicated ZMQ port.
 *
 * The publisher binds tcp://127.0.0.1:<port>. This subscriber connects.
 * Wire format matches packed protocol v4:
 *   [topic "token"][1280-byte JSON header][little-endian f32 token_state[64]]
 * Frames whose token length is not 64, or that contain a non-finite value,
 * are dropped. Only the newest accepted frame is retained. token_hz is the
 * number of accepted frames in the last one-second window.
 */

#ifndef ZMQ_TOKEN_SUBSCRIBER_HPP
#define ZMQ_TOKEN_SUBSCRIBER_HPP

#include "zmq_packed_message_subscriber.hpp"
#include "../control_start_safety.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>

class ZmqTokenSubscriber {
 public:
  static constexpr int kTokenDim = 64;
  static constexpr double kMinExecuteHz = 20.0;

  ZmqTokenSubscriber(const std::string& host, int port)
      : host_(host), port_(port) {}

  ZmqTokenSubscriber(const ZmqTokenSubscriber&) = delete;
  ZmqTokenSubscriber& operator=(const ZmqTokenSubscriber&) = delete;

  ~ZmqTokenSubscriber() { Stop(); }

  void Start() {
    if (subscriber_) return;
    subscriber_ = std::make_unique<ZMQPackedMessageSubscriber>(
        host_, port_, "token", /*timeout_ms=*/50, /*verbose=*/false,
        /*conflate=*/true, /*rcv_hwm=*/1);
    subscriber_->SetOnDecodedMessage(
        [this](const std::string&,
               const ZMQPackedMessageSubscriber::DecodedHeader& header,
               const std::vector<ZMQPackedMessageSubscriber::BufferView>& buffers) {
          this->OnMessage(header, buffers);
        });
    subscriber_->Start();
    std::cout << "[InferToken] Subscribing to token at tcp://" << host_ << ":"
              << port_ << std::endl;
  }

  void Stop() {
    if (subscriber_) {
      subscriber_->Stop();
      subscriber_.reset();
    }
  }

  bool CopyLatest(std::array<double, kTokenDim>& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!has_token_) return false;
    out = token_;
    return true;
  }

  double RateHz() const {
    std::lock_guard<std::mutex> lock(mutex_);
    PruneLocked(std::chrono::steady_clock::now());
    return static_cast<double>(arrivals_.size());
  }

 private:
  void OnMessage(
      const ZMQPackedMessageSubscriber::DecodedHeader& header,
      const std::vector<ZMQPackedMessageSubscriber::BufferView>& buffers) {
    int token_index = -1;
    for (size_t i = 0; i < header.fields.size(); ++i) {
      if (header.fields[i].name == "token_state") {
        token_index = static_cast<int>(i);
        break;
      }
    }
    if (token_index < 0 || token_index >= static_cast<int>(buffers.size())) return;

    const auto& field = header.fields[token_index];
    size_t count = 1;
    if (field.shape.empty()) return;
    for (size_t dim : field.shape) {
      if (dim == 0) return;
      count *= dim;
    }
    if (count != static_cast<size_t>(kTokenDim)) return;
    if (field.dtype != "f32" && field.dtype != "f64") return;

    const auto& buffer = buffers[token_index];
    const size_t width = field.dtype == "f64" ? 8 : 4;
    if (buffer.size < count * width) return;

    std::array<double, kTokenDim> decoded{};
    const bool swap = header.NeedsByteSwap();
    for (int i = 0; i < kTokenDim; ++i) {
      double value = 0.0;
      if (field.dtype == "f32") {
        float raw = 0.0f;
        std::memcpy(&raw, static_cast<const uint8_t*>(buffer.data) + i * 4, 4);
        if (swap) raw = byte_swap(raw);
        value = static_cast<double>(raw);
      } else {
        double raw = 0.0;
        std::memcpy(&raw, static_cast<const uint8_t*>(buffer.data) + i * 8, 8);
        if (swap) raw = byte_swap(raw);
        value = raw;
      }
      if (!control_start_safety::IsFinite(value)) return;
      decoded[static_cast<size_t>(i)] = value;
    }

    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    token_ = decoded;
    has_token_ = true;
    arrivals_.push_back(now);
    PruneLocked(now);
  }

  void PruneLocked(std::chrono::steady_clock::time_point now) const {
    const auto window = std::chrono::seconds(1);
    while (!arrivals_.empty() && now - arrivals_.front() > window) {
      arrivals_.pop_front();
    }
  }

  std::string host_;
  int port_;
  std::unique_ptr<ZMQPackedMessageSubscriber> subscriber_;
  mutable std::mutex mutex_;
  std::array<double, kTokenDim> token_{};
  bool has_token_ = false;
  mutable std::deque<std::chrono::steady_clock::time_point> arrivals_;
};

#endif  // ZMQ_TOKEN_SUBSCRIBER_HPP
