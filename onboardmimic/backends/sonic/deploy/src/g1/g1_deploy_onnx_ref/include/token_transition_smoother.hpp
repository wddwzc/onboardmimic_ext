/**
 * @file token_transition_smoother.hpp
 * @brief Smooth the motion token for a short window after its source changes.
 *
 * Tokens are FSQ codes on a 0.0625 grid. The caller names the token source
 * that drives the motors as a phase (for example standing, stream, frozen).
 * When the phase changes, the ramp starts from the token behind the last
 * committed motor command. The constructor picks how the ramp moves:
 *
 * - kRateLimit: each component moves toward the current token by at most one
 *   step per kStepPeriodS, computed in continuous code units. Components with
 *   equal gaps change on the same tick. There is no early finish; after
 *   kMaxDurationS the current token passes through unchanged.
 * - kSharedProgress: every tick, all components cover the same fraction of
 *   their remaining gap to the current token, so they move on a straight line
 *   and arrive together. The fraction is replanned from the current position
 *   each tick, so a jump in the current token never moves any component faster
 *   than the limit. The largest remaining gap moves one step per kStepPeriodS,
 *   faster only when that would not finish within kMaxDurationS. The ramp ends
 *   once it has moved and its output equals the current token.
 * - kPassThrough: no ramp. Every token passes through unchanged.
 *
 * In both ramp modes the output changes only once the continuous value is more
 * than half a step from it, so a target oscillating around a half step does not
 * flicker. Phase 0 means the decoder is not driving the motors and cancels the
 * ramp. A stale stream at the edge makes the target equal the origin, and the
 * ramp must still be armed when fresh tokens arrive: kSharedProgress does not
 * end before it has moved.
 */

#ifndef TOKEN_TRANSITION_SMOOTHER_HPP
#define TOKEN_TRANSITION_SMOOTHER_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

/// False passes every token through unchanged.
constexpr bool kTokenTransitionSmooth = true;

class TokenTransitionSmoother {
 public:
  enum class Mode {
    kRateLimit,       // Every component at the same speed, one step per kStepPeriodS at most.
    kSharedProgress,  // One fraction of the remaining gap for all components, so they arrive together.
    kPassThrough,     // No ramp, every token unchanged.
  };

  static constexpr double kStep = 0.0625;
  static constexpr double kStepPeriodS = 0.1;
  static constexpr double kMaxDurationS = 2.0;

  explicit TokenTransitionSmoother(Mode mode = Mode::kRateLimit) : mode_(mode) {}

  Mode mode() const { return mode_; }
  bool active() const { return active_; }

  /// One call per control tick, on the token about to be decoded.
  /// phase: token source driving the motors this tick. 0: not driving, cancel.
  /// A change to a non-zero phase starts a ramp from `from`, the token behind
  /// the last committed motor command. While the ramp runs, token is replaced.
  void Apply(std::vector<double>& token, int phase,
             const std::vector<double>& from, double dt) {
    if constexpr (!kTokenTransitionSmooth) return;
    if (mode_ == Mode::kPassThrough) return;
    if (phase == 0) {
      active_ = false;
      phase_ = 0;
      return;
    }
    if (phase != phase_) {
      Start(token, from, phase);
      phase_ = phase;
    }
    if (!active_) return;

    elapsed_s_ += dt;
    if (token.size() != pos_.size()) {
      active_ = false;
      std::cout << "[TokenSmooth] token size changed, pass through raw" << std::endl;
      return;
    }
    if (elapsed_s_ > kMaxDurationS + kEpsilon) {
      active_ = false;
      std::cout << "[TokenSmooth] timeout -> raw" << std::endl;
      return;
    }

    if (mode_ == Mode::kSharedProgress) {
      StepSharedProgress(token, dt);
    } else {
      StepRateLimit(token, dt);
    }
  }

 private:
  static constexpr double kEpsilon = 1e-9;

  const char* ModeName() const {
    switch (mode_) {
      case Mode::kRateLimit:
        return "rate limit";
      case Mode::kSharedProgress:
        return "shared progress";
      case Mode::kPassThrough:
        return "pass through";
    }
    return "unknown";
  }

  void Start(const std::vector<double>& token, const std::vector<double>& from, int phase) {
    active_ = false;
    if (token.empty() || from.size() != token.size()) return;
    pos_.resize(token.size());
    out_.resize(token.size());
    double max_gap = 0.0;
    for (size_t i = 0; i < token.size(); ++i) {
      pos_[i] = from[i] / kStep;
      out_[i] = std::round(pos_[i]);
      max_gap = std::max(max_gap, std::abs(token[i] / kStep - pos_[i]));
    }
    moved_ = false;
    elapsed_s_ = 0.0;
    active_ = true;
    std::cout << "[TokenSmooth] phase " << phase_ << " -> " << phase
              << ", max gap " << std::lround(max_gap) << " steps, " << ModeName() << std::endl;
  }

  void StepRateLimit(std::vector<double>& token, double dt) {
    const double max_move = dt / kStepPeriodS;
    for (size_t i = 0; i < token.size(); ++i) {
      const double target = token[i] / kStep;
      pos_[i] += std::clamp(target - pos_[i], -max_move, max_move);
      if (std::abs(pos_[i] - out_[i]) > 0.5 + kEpsilon) {
        out_[i] = std::round(pos_[i]);
      }
      token[i] = out_[i] * kStep;
    }
  }

  void StepSharedProgress(std::vector<double>& token, double dt) {
    double max_gap = 0.0;
    for (size_t i = 0; i < token.size(); ++i) {
      max_gap = std::max(max_gap, std::abs(token[i] / kStep - pos_[i]));
    }
    // A target on the origin, such as a stale stream at the edge, must not end the ramp.
    if (max_gap > 0.5) moved_ = true;
    const double remaining_s = kMaxDurationS - elapsed_s_ + dt;
    const double max_move = std::max(dt / kStepPeriodS, max_gap * dt / remaining_s);
    const double scale = max_gap > max_move ? max_move / max_gap : 1.0;

    bool caught_up = moved_;
    for (size_t i = 0; i < token.size(); ++i) {
      const double target = token[i] / kStep;
      pos_[i] += scale * (target - pos_[i]);
      if (std::abs(pos_[i] - out_[i]) > 0.5 + kEpsilon) {
        out_[i] = std::round(pos_[i]);
      }
      if (std::abs(target - out_[i]) > 0.5) caught_up = false;
      token[i] = out_[i] * kStep;
    }
    if (caught_up) {
      active_ = false;
      std::cout << "[TokenSmooth] shared progress done -> raw" << std::endl;
    }
  }

  const Mode mode_;
  std::vector<double> pos_;  // continuous code units
  std::vector<double> out_;  // integer code units sent last tick
  double elapsed_s_ = 0.0;
  bool moved_ = false;  // kSharedProgress: the ramp has had a gap to close
  bool active_ = false;
  int phase_ = 0;
};

#endif  // TOKEN_TRANSITION_SMOOTHER_HPP
