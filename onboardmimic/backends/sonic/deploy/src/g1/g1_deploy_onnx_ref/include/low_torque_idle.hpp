// Low-torque standing trims ankle, knee, and waist position targets after the
// decoder writes last_action. Later squat and relax states must enter from this hold.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>

struct LowTorqueStatus {
  int phase = 0;   // 0 off, 1 entering, 2 holding, 3 leaving
  int ready = 0;   // 1 when an enter request would be accepted
  std::string reason;
};

class LowTorqueIdle {
 public:
  static constexpr double kEnterS = 3.0;
  static constexpr double kExitS = 0.6;
  static constexpr double kSettleS = 0.25;
  static constexpr double kPitchLimit = 0.30;
  static constexpr double kRollLimit = 0.12;
  static constexpr double kKneeLimit = 0.35;
  static constexpr double kWaistPitchLimit = 0.20;
  static constexpr double kLowerBodyLimit = 0.20;
  static constexpr int kLeftKnee = 3;
  static constexpr int kRightKnee = 9;
  static constexpr int kWaistPitch = 14;
  // Hardware PR order: left pitch, left roll, right pitch, right roll.
  static constexpr std::array<int, 4> kAnkles{{4, 5, 10, 11}};

  bool loaded = false;
  std::array<double, 29> offsets{};

  // mode: 0 teleop, 1 infer, 2 dagger. request: 1 enter, -1 exit, 0 none.
  // planner_block is the teleop reason when planner_idle is false.
  struct Input {
    bool control_started = false;
    int mode = 0;
    bool planner_idle = false;
    std::string planner_block;
    bool joints_still = false;
    bool token_smoothing = false;
    bool vla_accepted = false;
    bool paused = false;
    int request = 0;
    double dt = 0.02;
  };

  struct Result {
    bool became_active = false;
    bool restored = false;
    bool refused = false;
    bool released = false;
    std::string event_reason;
  };

  bool LoadFile(const std::string& path, std::string& error) {
    loaded = false;
    offsets = {};
    std::ifstream file(path);
    if (!file) {
      error = "未加载低扭站立配置";
      return false;
    }
    bool saw_ankle = false;
    bool saw_knee = false;
    bool saw_waist = false;
    bool saw_lower = false;
    double knee = 0.0;
    double waist = 0.0;
    std::array<double, 4> ankles{};
    std::array<double, 15> lower{};
    std::string line;
    while (std::getline(file, line)) {
      const auto comment = line.find('#');
      if (comment != std::string::npos) line.erase(comment);
      if (!saw_lower && ParseLowerBody(line, lower, error)) {
        if (!error.empty()) return false;
        saw_lower = true;
      }
      if (!saw_knee && ParseScalar(line, "knee_offset_rad", knee, error)) {
        if (!error.empty()) return false;
        saw_knee = true;
      }
      if (!saw_waist && ParseScalar(line, "waist_pitch_offset_rad", waist, error)) {
        if (!error.empty()) return false;
        saw_waist = true;
      }
      if (!saw_ankle && ParseAnkles(line, ankles, error)) {
        if (!error.empty()) return false;
        saw_ankle = true;
      }
    }
    if (saw_lower) {
      for (int i = 0; i < 15; ++i) {
        if (!LowerBodyAllowed(i, lower[static_cast<size_t>(i)])) {
          error = "低扭站立偏移超出允许范围";
          return false;
        }
        offsets[static_cast<size_t>(i)] = lower[static_cast<size_t>(i)];
      }
    } else {
      if (!saw_ankle) {
        error = "低扭站立配置缺少踝偏移";
        return false;
      }
      if (std::abs(knee) > kKneeLimit || std::abs(waist) > kWaistPitchLimit ||
          std::abs(ankles[0]) > kPitchLimit || std::abs(ankles[2]) > kPitchLimit ||
          std::abs(ankles[1]) > kRollLimit || std::abs(ankles[3]) > kRollLimit) {
        error = "低扭站立偏移超出允许范围";
        return false;
      }
      offsets[kLeftKnee] = knee;
      offsets[kRightKnee] = knee;
      offsets[kWaistPitch] = waist;
      for (size_t i = 0; i < kAnkles.size(); ++i) offsets[kAnkles[i]] = ankles[i];
    }
    loaded = true;
    error.clear();
    return true;
  }

  Result Step(const Input& in) {
    Result out;
    if (in.dt > 0.0) {
      if (in.joints_still) still_s_ = std::min(kSettleS, still_s_ + in.dt);
      else still_s_ = 0.0;
    }
    std::string why;
    // A push moves the joints. That blocks a new entry, but it must not drop
    // a hold that was already accepted.
    const bool sustain = Sustain(in, why);
    const bool settled = still_s_ >= kSettleS;
    const bool entry = sustain && settled;
    if (sustain && !settled) why = "等待关节静止";
    if (in.request > 0) {
      if (!entry) {
        out.refused = true;
        out.event_reason = why;
      } else {
        hold_ = true;
      }
    } else if (in.request < 0) {
      hold_ = false;
    }
    if (hold_ && !sustain) {
      hold_ = false;
      out.released = true;
      out.refused = false;
      out.event_reason = why;
    }
    const bool rise = hold_ && sustain;
    const double previous = ramp_;
    const double duration = rise ? kEnterS : kExitS;
    if (in.dt > 0.0 && duration > 0.0) {
      ramp_ = std::clamp(previous + (rise ? 1.0 : -1.0) * in.dt / duration, 0.0, 1.0);
    }
    if (ramp_ >= 1.0 && previous < 1.0) out.became_active = true;
    if (ramp_ <= 0.0 && previous > 0.0) out.restored = true;

    if (ramp_ <= 0.0 && !rise) phase_ = 0;
    else if (rise && ramp_ < 1.0) phase_ = 1;
    else if (rise && ramp_ >= 1.0) phase_ = 2;
    else phase_ = 3;

    ready_ = entry && phase_ == 0;
    if (ready_) reason_.clear();
    else if (phase_ == 3) reason_ = "正在退出低扭站立";
    else if (phase_ != 0) reason_.clear();
    else reason_ = why;
    return out;
  }

  void Apply(std::array<float, 29>& q) const {
    if (!loaded || ramp_ <= 0.0) return;
    const double weight = ramp_ * ramp_ * (3.0 - 2.0 * ramp_);
    for (size_t i = 0; i < offsets.size(); ++i) {
      if (offsets[i] == 0.0) continue;
      q[i] += static_cast<float>(weight * offsets[i]);
    }
  }

  LowTorqueStatus status() const { return LowTorqueStatus{phase_, ready_ ? 1 : 0, reason_}; }
  double ramp() const { return ramp_; }
  bool holding() const { return hold_; }
  // Same conditions that keep a hold alive, used before handing motors back.
  bool CanHold(const Input& in, std::string& why) const { return Sustain(in, why); }

  // Hand the motors back after a rise that already reached the low-torque pose.
  void LatchHolding() {
    hold_ = true;
    ramp_ = 1.0;
    phase_ = 2;
    ready_ = false;
    still_s_ = kSettleS;
  }

 private:
  bool Sustain(const Input& in, std::string& why) const {
    if (!loaded) {
      why = "未加载低扭站立配置";
      return false;
    }
    if (!in.control_started) {
      why = "请先开始控制";
      return false;
    }
    if (in.mode == 2) {
      why = "dagger 不支持低扭站立";
      return false;
    }
    if (in.mode == 1) {
      if (in.paused) {
        why = "暂停中不能切换，请先重置姿态";
        return false;
      }
      if (in.vla_accepted) {
        why = "请先重置姿态，回到站立后再切换";
        return false;
      }
      if (in.token_smoothing) {
        why = "姿态重置尚未完成";
        return false;
      }
      return true;
    }
    if (!in.planner_idle) {
      why = in.planner_block.empty() ? "请先回到默认站姿" : in.planner_block;
      return false;
    }
    return true;
  }

  static bool ParseScalar(const std::string& line, const char* key, double& value, std::string& error) {
    const auto at = line.find(key);
    if (at == std::string::npos) return false;
    const auto colon = line.find(':', at + std::char_traits<char>::length(key));
    if (colon == std::string::npos) {
      error = "低扭站立配置格式错误";
      return true;
    }
    std::istringstream values(line.substr(colon + 1));
    double parsed = 0.0;
    if (!(values >> parsed) || !std::isfinite(parsed)) {
      error = "低扭站立偏移无效";
      return true;
    }
    double extra = 0.0;
    if (values >> extra) {
      error = "低扭站立偏移数量错误";
      return true;
    }
    value = parsed;
    error.clear();
    return true;
  }

  static bool LowerBodyAllowed(int index, double value) {
    const double magnitude = std::abs(value);
    if (index == kLeftKnee || index == kRightKnee) return magnitude <= kKneeLimit;
    if (index == kAnkles[0] || index == kAnkles[2]) return magnitude <= kPitchLimit;
    if (index == kAnkles[1] || index == kAnkles[3]) return magnitude <= kRollLimit;
    if (index == kWaistPitch) return magnitude <= kWaistPitchLimit;
    return magnitude <= kLowerBodyLimit;
  }

  static bool ParseLowerBody(const std::string& line, std::array<double, 15>& lower, std::string& error) {
    const auto key = line.find("lower_body_offsets_rad");
    if (key == std::string::npos) return false;
    const auto left = line.find('[', key);
    const auto right = line.find(']', left == std::string::npos ? 0 : left);
    if (left == std::string::npos || right == std::string::npos || right <= left) {
      error = "低扭站立配置格式错误";
      return true;
    }
    std::string body = line.substr(left + 1, right - left - 1);
    std::replace(body.begin(), body.end(), ',', ' ');
    std::istringstream values(body);
    for (double& item : lower) {
      if (!(values >> item) || !std::isfinite(item)) {
        error = "低扭站立偏移无效";
        return true;
      }
    }
    double extra = 0.0;
    if (values >> extra) {
      error = "低扭站立偏移数量错误";
      return true;
    }
    error.clear();
    return true;
  }

  static bool ParseAnkles(const std::string& line, std::array<double, 4>& ankles, std::string& error) {
    const auto key = line.find("ankle_target_offsets_rad");
    if (key == std::string::npos) return false;
    const auto left = line.find('[', key);
    const auto right = line.find(']', left == std::string::npos ? 0 : left);
    if (left == std::string::npos || right == std::string::npos || right <= left) {
      error = "低扭站立配置格式错误";
      return true;
    }
    std::string body = line.substr(left + 1, right - left - 1);
    std::replace(body.begin(), body.end(), ',', ' ');
    std::istringstream values(body);
    for (double& item : ankles) {
      if (!(values >> item) || !std::isfinite(item)) {
        error = "低扭站立偏移无效";
        return true;
      }
    }
    double extra = 0.0;
    if (values >> extra) {
      error = "低扭站立偏移数量错误";
      return true;
    }
    error.clear();
    return true;
  }

  bool hold_ = false;
  double ramp_ = 0.0;
  double still_s_ = 0.0;
  int phase_ = 0;
  bool ready_ = false;
  std::string reason_;
};
