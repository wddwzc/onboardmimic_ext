#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "../include/token_transition_smoother.hpp"

namespace {

using Smoother = TokenTransitionSmoother;

constexpr double kDt = 0.02;
constexpr double kStep = Smoother::kStep;

std::vector<double> Steps(const std::vector<double>& steps) {
  std::vector<double> token;
  for (double s : steps) token.push_back(s * kStep);
  return token;
}

/// Runs one tick on a copy of target and returns the output.
std::vector<double> Tick(Smoother& smoother, const std::vector<double>& target, int phase,
                         const std::vector<double>& from) {
  std::vector<double> token = target;
  smoother.Apply(token, phase, from, kDt);
  return token;
}

double MaxStepChange(const std::vector<double>& a, const std::vector<double>& b) {
  double max_change = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    max_change = std::max(max_change, std::abs(a[i] - b[i]) / kStep);
  }
  return max_change;
}

}  // namespace

TEST(TokenTransitionSmoother, FirstPhaseWithoutCommittedTokenPassesThrough) {
  Smoother smoother(Smoother::Mode::kSharedProgress);
  const auto target = Steps({3, -2, 1, 0});
  EXPECT_EQ(Tick(smoother, target, 1, {}), target);
  EXPECT_FALSE(smoother.active());
}

TEST(TokenTransitionSmoother, SharedProgressRampsAndArrivesTogether) {
  Smoother smoother(Smoother::Mode::kSharedProgress);
  const auto origin = Steps({0, 0, 0, 0});
  const auto target = Steps({10, 5, -4, 0});
  Tick(smoother, origin, 1, {});

  auto prev = origin;
  int ticks = 0;
  bool checked_midway = false;
  do {
    const auto out = Tick(smoother, target, 2, origin);
    EXPECT_LE(MaxStepChange(out, prev), 1.0 + 1e-9);
    if (!checked_midway && std::abs(out[0] / kStep - 5.0) < 1e-9) {
      // All components sit on the same straight line from origin to target.
      EXPECT_NEAR(out[1] / kStep, 2.5, 0.5 + 1e-9);
      EXPECT_NEAR(out[2] / kStep, -2.0, 0.5 + 1e-9);
      checked_midway = true;
    }
    prev = out;
    ++ticks;
  } while (smoother.active() && ticks < 200);

  EXPECT_TRUE(checked_midway);
  EXPECT_FALSE(smoother.active());
  EXPECT_LE(ticks * kDt, Smoother::kMaxDurationS + 1e-9);
  EXPECT_GT(ticks, 40);  // 10 steps at one step per 0.1 s
  EXPECT_EQ(prev, target);
  EXPECT_EQ(Tick(smoother, Steps({7, 7, 7, 7}), 2, origin), Steps({7, 7, 7, 7}));
}

TEST(TokenTransitionSmoother, TargetJumpMidRampStaysRateLimited) {
  Smoother smoother(Smoother::Mode::kSharedProgress);
  const auto origin = Steps({0, 0});
  Tick(smoother, origin, 1, {});

  auto prev = origin;
  int ticks = 0;
  do {
    const auto target = ticks < 10 ? Steps({8, -8}) : Steps({20, 4});
    const auto out = Tick(smoother, target, 2, origin);
    EXPECT_LE(MaxStepChange(out, prev), 1.0 + 1e-9);
    prev = out;
    ++ticks;
  } while (smoother.active() && ticks < 200);

  EXPECT_LE(ticks * kDt, Smoother::kMaxDurationS + 1e-9);
  EXPECT_EQ(prev, Steps({20, 4}));
}

TEST(TokenTransitionSmoother, TargetOnOriginKeepsRampArmed) {
  Smoother smoother(Smoother::Mode::kSharedProgress);
  const auto origin = Steps({2, -1});
  Tick(smoother, origin, 1, {});

  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(Tick(smoother, origin, 2, origin), origin);
    EXPECT_TRUE(smoother.active());
  }

  const auto target = Steps({6, -1});
  const auto out = Tick(smoother, target, 2, origin);
  EXPECT_LE(MaxStepChange(out, origin), 1.0 + 1e-9);
  EXPECT_NE(out, target);
  EXPECT_TRUE(smoother.active());
}

TEST(TokenTransitionSmoother, PhaseZeroCancelsAndMismatchedOriginDoesNotStart) {
  Smoother smoother(Smoother::Mode::kSharedProgress);
  const auto origin = Steps({0, 0});
  const auto target = Steps({10, 10});
  Tick(smoother, origin, 1, {});
  Tick(smoother, target, 2, origin);
  ASSERT_TRUE(smoother.active());

  EXPECT_EQ(Tick(smoother, target, 0, origin), target);
  EXPECT_FALSE(smoother.active());

  EXPECT_EQ(Tick(smoother, target, 1, Steps({0, 0, 0})), target);
  EXPECT_FALSE(smoother.active());
}

TEST(TokenTransitionSmoother, TimeoutPassesRawThrough) {
  Smoother smoother(Smoother::Mode::kSharedProgress);
  const auto origin = Steps({1, 1});
  Tick(smoother, origin, 1, {});

  const int max_ticks = static_cast<int>(std::round(Smoother::kMaxDurationS / kDt));
  for (int i = 0; i < max_ticks - 1; ++i) Tick(smoother, origin, 2, origin);
  EXPECT_TRUE(smoother.active());
  for (int i = 0; i < 3; ++i) Tick(smoother, origin, 2, origin);
  EXPECT_FALSE(smoother.active());

  const auto target = Steps({9, -9});
  EXPECT_EQ(Tick(smoother, target, 2, origin), target);
}
