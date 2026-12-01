// Squat, relax, and return-to-stand for maintenance mode.
// Low-torque standing remains the only door to normal control.
#pragma once

#include "low_torque_idle.hpp"
#include "robot_parameters.hpp"

#include <vector>
#include "policy_parameters.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

class MaintenanceMode {
  struct Track {
    std::vector<double> t;
    std::vector<std::array<double, 29>> q;
    double duration() const { return t.empty() ? 0.0 : t.back(); }
  };
  enum class Play { None, ArmToFold, Fold, Prepare, Rise, ArmToLow };

 public:
  static constexpr int kNormal = 0;
  static constexpr int kLowEnter = 1;
  static constexpr int kLowHold = 2;
  static constexpr int kLowExit = 3;
  static constexpr int kSquatting = 4;
  static constexpr int kSquatHold = 5;
  static constexpr int kRelaxing = 6;
  static constexpr int kRelaxed = 7;
  static constexpr int kRecovering = 8;
  static constexpr int kRising = 9;
  static constexpr int kAmbiguous = 10;

  enum class Action {
    None = 0,
    EnterLow = 1,
    ExitLow = 2,
    Squat = 3,
    Relax = 4,
    Recover = 5,
    Rise = 6,
    BootStand = 7,
    BootSquat = 8,
  };

  enum class Boot { Pending, Stand, Squat, SquatRelaxed, Ambiguous };

  struct Input {
    bool control_started = false;
    int mode = 0;
    bool planner_idle = false;
    std::string planner_block;
    bool joints_still = false;
    bool token_smoothing = false;
    bool vla_accepted = false;
    bool paused = false;
    double dt = 0.02;
    std::array<double, 29> q{};
    bool q_valid = false;
  };

  struct Result {
    bool refused = false;
    std::string message;
  };

  bool LoadOffsets(const std::string& path, std::string& error) { return low_torque_.LoadFile(path, error); }
  bool offsets_loaded() const { return low_torque_.loaded; }
  const std::array<double, 29>& offsets() const { return low_torque_.offsets; }

  bool LoadPoses(const std::string& path, std::string& error) {
    poses_loaded_ = false;
    std::ifstream file(path);
    if (!file) {
      error = "未加载蹲姿模板";
      return false;
    }
    bool saw_squat = false;
    bool saw_stand = false;
    std::string line;
    while (std::getline(file, line)) {
      const auto comment = line.find('#');
      if (comment != std::string::npos) line.erase(comment);
      if (!saw_squat && ParseJoints(line, "squat_q", squat_q_, error)) {
        if (!error.empty()) return false;
        saw_squat = true;
      }
      if (!saw_stand && ParseJoints(line, "low_torque_stand_q", stand_q_, error)) {
        if (!error.empty()) return false;
        saw_stand = true;
      }
      if (!ParseOptionalRad(line, "squat_elbow_rad", elbow_target_, 2.09, error)) return false;
      if (!ParseOptionalRad(line, "squat_shoulder_yaw_rad", shoulder_yaw_, 2.6, error)) return false;
    }
    if (!saw_squat || !saw_stand) {
      error = "维护姿态模板缺少 squat_q 或 low_torque_stand_q";
      return false;
    }
    poses_loaded_ = true;
    error.clear();
    return true;
  }

  bool poses_loaded() const { return poses_loaded_; }
  bool boot_squat_requested() const { return want_squat_; }
  bool gains_loaded() const { return gains_loaded_; }
  double Kp(int i) const { return gains_loaded_ && i < 15 ? lower_kp_[static_cast<size_t>(i)] : kps[i]; }
  double Kd(int i) const {
    if (ankle_kd_loaded_ && (i == LowTorqueIdle::kAnkles[0] || i == LowTorqueIdle::kAnkles[2])) {
      return ankle_pitch_kd_;
    }
    return kds[i];
  }

  bool LoadGains(const std::string& path, std::string& error) {
    gains_loaded_ = false;
    std::ifstream file(path);
    if (!file) {
      error = "未加载维护刚度配置";
      return false;
    }
    std::array<double, 29> parsed{};
    bool saw = false;
    bool saw_ankle_kd = false;
    double ankle_kd = 0.0;
    std::string line;
    while (std::getline(file, line)) {
      const auto comment = line.find('#');
      if (comment != std::string::npos) line.erase(comment);
      if (!saw_ankle_kd && line.find("ankle_pitch_kd") != std::string::npos) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) {
          error = "维护刚度配置格式错误";
          return false;
        }
        std::istringstream kd_values(line.substr(colon + 1));
        if (!(kd_values >> ankle_kd) || !std::isfinite(ankle_kd) || ankle_kd <= 0.0 || ankle_kd > 50.0) {
          error = "踝俯仰阻尼无效";
          return false;
        }
        saw_ankle_kd = true;
        continue;
      }
      const auto at = line.find("lower_body_kp");
      if (at == std::string::npos) continue;
      const auto left = line.find('[', at);
      const auto right = line.find(']', left == std::string::npos ? 0 : left);
      if (left == std::string::npos || right == std::string::npos || right <= left) {
        error = "维护刚度配置格式错误";
        return false;
      }
      std::string body = line.substr(left + 1, right - left - 1);
      std::replace(body.begin(), body.end(), ',', ' ');
      std::istringstream values(body);
      for (int i = 0; i < 15; ++i) {
        if (!(values >> parsed[static_cast<size_t>(i)]) || !std::isfinite(parsed[static_cast<size_t>(i)]) ||
            parsed[static_cast<size_t>(i)] <= 0.0 || parsed[static_cast<size_t>(i)] > kMaxKp) {
          error = "维护刚度数值无效";
          return false;
        }
      }
      double extra = 0.0;
      if (values >> extra) {
        error = "维护刚度需要 15 个数";
        return false;
      }
      saw = true;
    }
    if (!saw) {
      error = "维护刚度配置缺少 lower_body_kp";
      return false;
    }
    std::copy_n(parsed.begin(), 15, lower_kp_.begin());
    if (saw_ankle_kd) {
      ankle_pitch_kd_ = ankle_kd;
      ankle_kd_loaded_ = true;
    }
    gains_loaded_ = true;
    error.clear();
    return true;
  }

  bool LoadBootPose(const std::string& path, std::string& error) {
    std::ifstream file(path);
    if (!file) {
      error = "未找到起始姿态配置";
      return false;
    }
    bool saw = false;
    std::string line;
    while (std::getline(file, line)) {
      const auto comment = line.find('#');
      if (comment != std::string::npos) line.erase(comment);
      const auto at = line.find("boot_pose");
      if (at == std::string::npos) continue;
      const auto colon = line.find(':', at + 9);
      if (colon == std::string::npos) {
        error = "起始姿态配置格式错误";
        return false;
      }
      std::string value = line.substr(colon + 1);
      const auto begin = value.find_first_not_of(" \t\r");
      const auto end = value.find_last_not_of(" \t\r");
      value = begin == std::string::npos ? std::string() : value.substr(begin, end - begin + 1);
      if (value == "squat") want_squat_ = true;
      else if (value == "stand") want_squat_ = false;
      else {
        error = "起始姿态只能是 stand 或 squat";
        return false;
      }
      saw = true;
    }
    if (!saw) {
      error = "起始姿态配置缺少 boot_pose";
      return false;
    }
    error.clear();
    return true;
  }

  void Request(Action action) { request_.store(static_cast<int>(action)); }

  Result Step(const Input& in) {
    Result out;
    const Action action = TakeRequest();
    if (OwnsTrajectory()) {
      out = AdvanceTrajectory(in, action);
    } else {
      out = AdvanceLowTorque(in, action);
    }
    if (!out.message.empty()) std::cout << out.message << std::endl;
    return out;
  }

  bool OwnsCommand() const { return OwnsTrajectory() || boot_hold_; }
  const MotorCommand& Command() const { return command_; }
  void ApplyLowTorque(std::array<float, 29>& q) const {
    if (!OwnsTrajectory()) low_torque_.Apply(q);
  }
  bool BlocksInference() const {
    return OwnsCommand() || low_torque_.holding() || low_torque_.ramp() > 0.0;
  }

  LowTorqueStatus low_torque_status() const { return low_torque_.status(); }
  int phase() const { return phase_; }
  const std::string& reason() const { return reason_; }
  bool tracks_loaded() const { return tracks_loaded_; }
  double fold_duration() const { return fold_.duration(); }
  double prepare_duration() const { return prepare_.duration(); }
  double rise_duration() const { return rise_.duration(); }
  double arm_to_fold_duration() const { return arm_to_fold_.duration(); }
  double arm_to_low_duration() const { return arm_to_low_.duration(); }
  const std::array<double, 29>& squat_template() const { return squat_q_; }
  const std::array<double, 29>& stand_template() const { return stand_q_; }

  bool LoadTracks(const std::string& path, std::string& error) {
    tracks_loaded_ = false;
    std::ifstream file(path);
    if (!file) {
      error = "未加载下蹲轨迹";
      return false;
    }
    std::string line;
    if (!std::getline(file, line)) {
      error = "下蹲轨迹是空的";
      return false;
    }
    Track fold;
    Track prepare;
    Track rise;
    std::string expect = "fold";
    while (std::getline(file, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      std::array<double, 29> q{};
      double time = 0.0;
      std::string name;
      if (!ParseTrackRow(line, name, time, q, error)) return false;
      if (name != expect) {
        if (expect == "fold" && name == "prepare" && fold.t.size() >= 2) expect = "prepare";
        else if (expect == "prepare" && name == "rise" && prepare.t.size() >= 2) expect = "rise";
        else {
          error = "下蹲轨迹阶段顺序错误";
          return false;
        }
      }
      Track& track = expect == "fold" ? fold : expect == "prepare" ? prepare : rise;
      track.t.push_back(time);
      track.q.push_back(q);
    }
    if (fold.t.size() < 2 || prepare.t.size() < 2 || rise.t.size() < 2) {
      error = "下蹲轨迹阶段不完整";
      return false;
    }
    Stretch(fold);
    Stretch(prepare);
    Stretch(rise);
    fold_ = std::move(fold);
    prepare_ = std::move(prepare);
    rise_ = std::move(rise);
    squat_q_ = fold_.q.back();
    poses_loaded_ = true;
    tracks_loaded_ = true;
    error.clear();
    return true;
  }

  bool boot_decided() const { return boot_ != Boot::Pending; }
  bool UsesStandInit() const { return boot_ == Boot::Stand; }

  // The pose is chosen before launch. No stillness, error, or knee filter.
  void SelectBoot(const std::array<double, 29>& q) {
    if (boot_ != Boot::Pending) return;
    if (want_squat_ && poses_loaded_) {
      BeginSquatBoot(q);
      std::cout << "[Maintenance] Boot pose squat; ramping stiffness over 3 s." << std::endl;
      return;
    }
    if (want_squat_) {
      std::cout << "[Maintenance] Squat boot requested without a pose template; using stand init."
                << std::endl;
    } else {
      std::cout << "[Maintenance] Boot pose stand." << std::endl;
    }
    boot_ = Boot::Stand;
    phase_ = kNormal;
    reason_.clear();
  }

  // Writes the boot command. Returns true when Init may enter CONTROL.
  bool BootCommand(const std::array<double, 29>& q, const std::array<double, 29>& dq, double dt,
                   MotorCommand& out) {
    (void)dq;
    TakeRequest();
    if (boot_ == Boot::Squat) {
      if (!boot_blend_started_) {
        from_q_ = q;
        boot_blend_started_ = true;
        blend_t_ = 0.0;
        blend_duration_ = 3.0;
      }
      blend_t_ = std::min(blend_duration_, blend_t_ + std::max(0.0, dt));
      const double s = blend_duration_ > 0.0 ? blend_t_ / blend_duration_ : 1.0;
      Drive(Mix(from_q_, WithElbows(squat_q_), s), true, s);
      phase_ = blend_t_ >= blend_duration_ ? kSquatHold : kSquatting;
      // Once the squat is held, the trajectory phase owns the motors. Keeping
      // the boot flag would block the decoder after a later rise.
      boot_hold_ = phase_ != kSquatHold;
      if (phase_ == kSquatHold) reason_ = "受控蹲姿";
      out = command_;
      return phase_ == kSquatHold;
    }
    out = command_;
    return false;
  }

 private:
  static double Smooth(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }

  static double MoveDuration(const std::array<double, 29>& from, const std::array<double, 29>& to) {
    double delta = 0.0;
    for (int i = 0; i < 29; ++i) delta = std::max(delta, std::abs(from[i] - to[i]));
    return std::max(2.0, 1.5 * delta / 0.65);
  }

  static std::array<double, 29> Mix(const std::array<double, 29>& from, const std::array<double, 29>& to, double s) {
    std::array<double, 29> out{};
    for (int i = 0; i < 29; ++i) out[i] = (1.0 - s) * from[i] + s * to[i];
    return out;
  }

  void Drive(const std::array<double, 29>& q, bool stiff, double gain = 1.0) {
    const double scale = stiff ? std::clamp(gain, 0.0, 1.0) : 0.0;
    command_ = {};
    for (int i = 0; i < G1_NUM_MOTOR; ++i) {
      command_.q_target[i] = static_cast<float>(q[i]);
      command_.kp[i] = static_cast<float>(Kp(i) * scale);
      command_.kd[i] = static_cast<float>(Kd(i) * scale);
    }
  }

  void HoldMeasured(const std::array<double, 29>& q, bool stiff) { Drive(q, stiff); }

  void BeginSquatBoot(const std::array<double, 29>& q) {
    (void)q;
    boot_ = Boot::Squat;
    boot_hold_ = true;
    boot_blend_started_ = false;
    phase_ = kSquatting;
    reason_ = "正在收到蹲姿";
  }

  bool OwnsTrajectory() const {
    return phase_ == kSquatting || phase_ == kSquatHold || phase_ == kRelaxing || phase_ == kRelaxed ||
           phase_ == kRecovering || phase_ == kRising || phase_ == kAmbiguous;
  }

  Action TakeRequest() { return static_cast<Action>(request_.exchange(0)); }

  void Refuse(Result& out, const std::string& why) {
    out.refused = true;
    out.message = "[Maintenance] Request rejected: " + why;
    reason_ = why;
  }

  static LowTorqueIdle::Input LowInput(const Input& in) {
    LowTorqueIdle::Input low;
    low.control_started = in.control_started;
    low.mode = in.mode;
    low.planner_idle = in.planner_idle;
    low.planner_block = in.planner_block;
    low.joints_still = in.joints_still;
    low.token_smoothing = in.token_smoothing;
    low.vla_accepted = in.vla_accepted;
    low.paused = in.paused;
    low.dt = in.dt;
    return low;
  }

  Result AdvanceLowTorque(const Input& in, Action action) {
    Result out;
    if (action == Action::Squat) {
      if (!tracks_loaded_) return Refuse(out, "未加载下蹲轨迹"), out;
      if (phase_ != kLowHold || !in.q_valid) return Refuse(out, "请先保持低扭站立"), out;
      entry_q_ = in.q;
      have_entry_ = true;
      arm_to_fold_ = MakeBridge(in.q, fold_.q.front());
      play_ = Play::ArmToFold;
      play_t_ = 0.0;
      phase_ = kSquatting;
      reason_ = "正在下蹲";
      Drive(in.q, true);
      out.message = "[Maintenance] Bridging into the fold trajectory.";
      return out;
    }
    if (action == Action::Relax || action == Action::Recover || action == Action::Rise ||
        action == Action::BootStand || action == Action::BootSquat) {
      return Refuse(out, "当前阶段不能执行该动作"), out;
    }
    LowTorqueIdle::Input low = LowInput(in);
    if (action == Action::EnterLow) low.request = 1;
    else if (action == Action::ExitLow) low.request = -1;
    const auto stepped = low_torque_.Step(low);
    const auto status = low_torque_.status();
    if (status.phase == 1) phase_ = kLowEnter;
    else if (status.phase == 2) phase_ = kLowHold;
    else if (status.phase == 3) phase_ = kLowExit;
    else phase_ = kNormal;
    reason_ = status.reason;
    if (stepped.refused) out.message = "[SONIC] Low-torque Idle refused: " + stepped.event_reason;
    else if (stepped.released) out.message = "[SONIC] Low-torque Idle releasing: " + stepped.event_reason;
    else if (stepped.became_active) out.message = "[SONIC] Low-torque Idle active.";
    else if (stepped.restored) out.message = "[SONIC] Native ankle targets restored.";
    return out;
  }

  Result AdvanceTrajectory(const Input& in, Action action) {
    Result out;
    if (action == Action::Relax && phase_ == kSquatHold) {
      if (!in.joints_still) return Refuse(out, "等待关节静止"), out;
      phase_ = kRelaxing;
      blend_t_ = 0.0;
      blend_duration_ = 2.0;
      out.message = "[Maintenance] Unloading squat stiffness.";
    } else if (action == Action::Recover && phase_ == kRelaxed) {
      if (!in.joints_still || !in.q_valid) return Refuse(out, "等待关节静止"), out;
      if (!poses_loaded_) return Refuse(out, "未加载蹲姿模板"), out;
      from_q_ = in.q;
      blend_t_ = 0.0;
      blend_duration_ = std::max(2.0, MaxError(in.q, squat_q_) / 0.65);
      phase_ = kRecovering;
      play_ = Play::None;
      Drive(in.q, true, 0.0);
      out.message = "[Maintenance] Restoring squat torque.";
    } else if (action == Action::Rise && phase_ == kSquatHold) {
      if (!in.joints_still || !in.q_valid) return Refuse(out, "等待关节静止"), out;
      if (!tracks_loaded_) return Refuse(out, "未加载下蹲轨迹"), out;
      std::string why;
      if (!low_torque_.CanHold(LowInput(in), why)) {
        return Refuse(out, "站起后无法交回低扭站立：" + why), out;
      }
      play_ = Play::Prepare;
      play_t_ = 0.0;
      phase_ = kRising;
      reason_ = "正在站起";
      Drive(in.q, true);
      out.message = "[Maintenance] Playing prepare, rise, then the return bridge.";
    } else if (action != Action::None && action != Action::Relax && action != Action::Recover && action != Action::Rise) {
      Refuse(out, "下蹲过程中不接受该切换");
    }

    if (phase_ == kSquatting || phase_ == kRising) {
      AdvanceTrack(std::max(0.0, in.dt), out);
      return out;
    }
    if (phase_ == kRecovering) {
      blend_t_ = std::min(blend_duration_, blend_t_ + std::max(0.0, in.dt));
      const double s = blend_duration_ > 0.0 ? blend_t_ / blend_duration_ : 1.0;
      Drive(Mix(from_q_, WithElbows(squat_q_), s), true, s);
      if (blend_t_ >= blend_duration_) {
        phase_ = kSquatHold;
        reason_ = "受控蹲姿";
        out.message = "[Maintenance] Controlled squat holding.";
      } else {
        reason_ = "正在恢复蹲姿";
      }
      return out;
    }
    if (phase_ == kRelaxing) {
      blend_t_ = std::min(blend_duration_, blend_t_ + std::max(0.0, in.dt));
      const double s = Smooth(blend_t_ / blend_duration_);
      Drive(WithElbows(squat_q_), true);
      for (int i = 0; i < G1_NUM_MOTOR; ++i) {
        command_.kp[i] = static_cast<float>(Kp(i) * (1.0 - s));
        command_.kd[i] = static_cast<float>(Kd(i) * (1.0 - s));
        command_.tau_ff[i] = 0.0f;
      }
      if (blend_t_ >= blend_duration_) {
        phase_ = kRelaxed;
        if (in.q_valid) HoldMeasured(in.q, false);
        reason_ = "已放松";
        out.message = "[Maintenance] Folded and relaxed.";
      }
      return out;
    }
    if (phase_ == kRelaxed) {
      if (in.q_valid) HoldMeasured(in.q, false);
      return out;
    }
    if (phase_ == kSquatHold) {
      Drive(WithElbows(squat_q_), true);
      if (!out.refused && action != Action::None) reason_ = "受控蹲姿";
    }
    return out;
  }

  void StartMove(const std::array<double, 29>& from, const std::array<double, 29>& to, int phase, bool stiff) {
    from_q_ = from;
    blend_t_ = 0.0;
    blend_duration_ = MoveDuration(from, to);
    phase_ = phase;
    Drive(from, stiff);
  }

  static double MaxError(const std::array<double, 29>& a, const std::array<double, 29>& b) {
    double delta = 0.0;
    for (int i = 0; i < 29; ++i) delta = std::max(delta, std::abs(a[i] - b[i]));
    return delta;
  }

  static void Stretch(Track& track) {
    std::vector<double> clock(track.t.size(), 0.0);
    double previous = 0.0;
    for (size_t i = 1; i < track.t.size(); ++i) {
      const double recorded = track.t[i];
      const double dt = std::max(recorded - previous, MaxError(track.q[i], track.q[i - 1]) / 0.65);
      clock[i] = clock[i - 1] + dt;
      previous = recorded;
    }
    track.t.swap(clock);
  }

  static std::array<double, 29> Sample(const Track& track, double time) {
    if (track.t.empty()) return {};
    if (time <= track.t.front()) return track.q.front();
    if (time >= track.t.back()) return track.q.back();
    const auto right = std::upper_bound(track.t.begin(), track.t.end(), time);
    const size_t r = static_cast<size_t>(right - track.t.begin());
    const size_t l = r - 1;
    const double span = track.t[r] - track.t[l];
    const double w = span > 0.0 ? (time - track.t[l]) / span : 0.0;
    std::array<double, 29> out{};
    for (int i = 0; i < 29; ++i) out[i] = (1.0 - w) * track.q[l][i] + w * track.q[r][i];
    return out;
  }

  static bool ParseTrackRow(const std::string& line, std::string& name, double& time,
                             std::array<double, 29>& q, std::string& error) {
    std::istringstream row(line);
    if (!std::getline(row, name, ',')) {
      error = "下蹲轨迹格式错误";
      return false;
    }
    auto number = [&](double& value) {
      std::string field;
      if (!std::getline(row, field, ',')) return false;
      size_t end = 0;
      try {
        value = std::stod(field, &end);
      } catch (const std::exception&) {
        return false;
      }
      return end == field.size() && std::isfinite(value);
    };
    if (!number(time)) {
      error = "下蹲轨迹时间无效";
      return false;
    }
    for (int i = 0; i < 3; ++i) {
      double ignored = 0.0;
      if (!number(ignored)) {
        error = "下蹲轨迹格式错误";
        return false;
      }
    }
    for (double& value : q) {
      if (!number(value)) {
        error = "下蹲轨迹关节无效";
        return false;
      }
    }
    error.clear();
    return true;
  }

  const Track* TrackFor(Play play) const {
    if (play == Play::ArmToFold) return &arm_to_fold_;
    if (play == Play::Fold) return &fold_;
    if (play == Play::Prepare) return &prepare_;
    if (play == Play::Rise) return &rise_;
    if (play == Play::ArmToLow) return &arm_to_low_;
    return nullptr;
  }

  Play NextPlay(Play play) const {
    if (play == Play::ArmToFold) return Play::Fold;
    if (play == Play::Prepare) return Play::Rise;
    if (play == Play::Rise) return Play::ArmToLow;
    return Play::None;
  }

  static Track MakeBridge(const std::array<double, 29>& from, const std::array<double, 29>& to) {
    double delta = 0.0;
    for (int i = 0; i < 29; ++i) delta = std::max(delta, std::abs(from[i] - to[i]));
    const double duration = std::max(1.0, 1.5 * delta / 0.65);
    const int steps = std::max(2, static_cast<int>(std::lround(duration / 0.02)));
    const double total = (steps - 1) * 0.02;
    Track track;
    track.t.reserve(static_cast<size_t>(steps));
    track.q.reserve(static_cast<size_t>(steps));
    for (int k = 0; k < steps; ++k) {
      const double t = k * 0.02;
      const double u = total > 0.0 ? t / total : 1.0;
      const double s = u * u * (3.0 - 2.0 * u);
      std::array<double, 29> q{};
      for (int i = 0; i < 29; ++i) q[i] = (1.0 - s) * from[i] + s * to[i];
      track.t.push_back(t);
      track.q.push_back(q);
    }
    return track;
  }

  double KneeFlex(const std::array<double, 29>& q) const {
    if (!tracks_loaded_ || fold_.q.size() < 2) return 0.0;
    const double stand = 0.5 * (fold_.q.front()[LowTorqueIdle::kLeftKnee] + fold_.q.front()[LowTorqueIdle::kRightKnee]);
    const double squat = 0.5 * (fold_.q.back()[LowTorqueIdle::kLeftKnee] + fold_.q.back()[LowTorqueIdle::kRightKnee]);
    if (std::abs(squat - stand) < 1e-3) return 0.0;
    const double knee = 0.5 * (q[LowTorqueIdle::kLeftKnee] + q[LowTorqueIdle::kRightKnee]);
    return std::clamp((knee - stand) / (squat - stand), 0.0, 1.0);
  }

  std::array<double, 29> WithElbows(std::array<double, 29> q) const {
    const double weight = KneeFlex(q);
    if (weight <= 0.0) return q;
    constexpr int kLeftShoulderYaw = 17;
    constexpr int kLeftElbow = 18;
    constexpr int kRightShoulderYaw = 24;
    constexpr int kRightElbow = 25;
    q[kLeftElbow] = (1.0 - weight) * q[kLeftElbow] + weight * elbow_target_;
    q[kRightElbow] = (1.0 - weight) * q[kRightElbow] + weight * elbow_target_;
    q[kLeftShoulderYaw] = (1.0 - weight) * q[kLeftShoulderYaw] + weight * shoulder_yaw_;
    q[kRightShoulderYaw] = (1.0 - weight) * q[kRightShoulderYaw] + weight * (-shoulder_yaw_);
    return q;
  }

  void AdvanceTrack(double dt, Result& out) {
    if (play_ == Play::None) return;
    play_t_ += dt;
    const Track* track = TrackFor(play_);
    while (track != nullptr && play_t_ >= track->duration()) {
      const double extra = play_t_ - track->duration();
      const Play next = NextPlay(play_);
      if (next == Play::None) {
        play_t_ = track->duration();
        break;
      }
      if (next == Play::ArmToLow) {
        arm_to_low_ = MakeBridge(Sample(*track, track->duration()), have_entry_ ? entry_q_ : stand_q_);
      }
      play_ = next;
      play_t_ = extra;
      track = TrackFor(play_);
    }
    if (track == nullptr) return;
    Drive(WithElbows(Sample(*track, play_t_)), true);
    const bool finished = NextPlay(play_) == Play::None && play_t_ >= track->duration() - 1e-9;
    if (!finished) {
      reason_ = phase_ == kRising ? "正在站起" : "正在下蹲";
      return;
    }
    play_ = Play::None;
    if (phase_ == kRising) {
      low_torque_.LatchHolding();
      phase_ = kLowHold;
      reason_.clear();
      out.message = "[Maintenance] Low-torque stand restored.";
    } else {
      phase_ = kSquatHold;
      reason_ = "受控蹲姿";
      out.message = "[Maintenance] Controlled squat holding.";
    }
  }

  static bool ParseOptionalRad(const std::string& line, const char* key, double& value, double limit,
                                std::string& error) {
    if (line.find(key) == std::string::npos) return true;
    const auto colon = line.find(':');
    if (colon == std::string::npos) {
      error = "维护姿态模板格式错误";
      return false;
    }
    std::istringstream values(line.substr(colon + 1));
    double parsed = 0.0;
    if (!(values >> parsed) || !std::isfinite(parsed) || std::abs(parsed) > limit) {
      error = "关节角度超出范围";
      return false;
    }
    value = parsed;
    error.clear();
    return true;
  }

  static bool ParseJoints(const std::string& line, const char* key, std::array<double, 29>& out, std::string& error) {
    const auto at = line.find(key);
    if (at == std::string::npos) return false;
    const auto left = line.find('[', at);
    const auto right = line.find(']', left == std::string::npos ? 0 : left);
    if (left == std::string::npos || right == std::string::npos || right <= left) {
      error = "维护姿态模板格式错误";
      return true;
    }
    std::string body = line.substr(left + 1, right - left - 1);
    std::replace(body.begin(), body.end(), ',', ' ');
    std::istringstream values(body);
    for (double& value : out) {
      if (!(values >> value) || !std::isfinite(value)) {
        error = "维护姿态模板数值无效";
        return true;
      }
    }
    double extra = 0.0;
    if (values >> extra) {
      error = "维护姿态模板关节数量错误";
      return true;
    }
    error.clear();
    return true;
  }

  LowTorqueIdle low_torque_;
  bool poses_loaded_ = false;
  bool tracks_loaded_ = false;
  bool want_squat_ = false;
  static constexpr double kMaxKp = 300.0;
  bool gains_loaded_ = false;
  bool ankle_kd_loaded_ = false;
  double ankle_pitch_kd_ = 0.0;
  double elbow_target_ = 2.09;
  double shoulder_yaw_ = 1.57;
  std::array<double, 15> lower_kp_{};
  Track fold_{};
  Track prepare_{};
  Track rise_{};
  Track arm_to_fold_{};
  Track arm_to_low_{};
  Play play_ = Play::None;
  double play_t_ = 0.0;
  bool have_entry_ = false;
  std::array<double, 29> entry_q_{};
  std::array<double, 29> squat_q_{};
  std::array<double, 29> stand_q_{};
  std::array<double, 29> from_q_{};
  MotorCommand command_{};
  int phase_ = kNormal;
  std::atomic<int> request_{0};
  std::string reason_;
  double blend_t_ = 0.0;
  double blend_duration_ = 2.0;
  Boot boot_ = Boot::Pending;
  bool boot_hold_ = false;
  bool boot_blend_started_ = false;
};
