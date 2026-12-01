#include <gtest/gtest.h>

#include "../include/low_torque_idle.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

std::string ShippedConfig() {
  std::filesystem::path here(__FILE__);
  return (here.parent_path() / "../../../../configs/sonic_low_torque_idle.yaml").lexically_normal().string();
}

LowTorqueIdle::Input Settled(int mode) {
  LowTorqueIdle::Input in;
  in.control_started = true;
  in.mode = mode;
  in.joints_still = true;
  in.dt = LowTorqueIdle::kSettleS;
  if (mode == 0) in.planner_idle = true;
  return in;
}

void Settle(LowTorqueIdle& idle, LowTorqueIdle::Input& in) {
  in.request = 0;
  in.dt = LowTorqueIdle::kSettleS;
  in.joints_still = true;
  idle.Step(in);
}

}  // namespace

TEST(LowTorqueIdle, LoadsShippedOffsets) {
  LowTorqueIdle idle;
  std::string error;
  ASSERT_TRUE(idle.LoadFile(ShippedConfig(), error)) << error;
  EXPECT_DOUBLE_EQ(idle.offsets[LowTorqueIdle::kLeftKnee], 0.12);
  EXPECT_DOUBLE_EQ(idle.offsets[LowTorqueIdle::kRightKnee], 0.12);
  EXPECT_DOUBLE_EQ(idle.offsets[LowTorqueIdle::kWaistPitch], -0.08);
  EXPECT_DOUBLE_EQ(idle.offsets[LowTorqueIdle::kAnkles[0]], 0.24);
  EXPECT_DOUBLE_EQ(idle.offsets[LowTorqueIdle::kAnkles[1]], 0.06);
  EXPECT_DOUBLE_EQ(idle.offsets[LowTorqueIdle::kAnkles[2]], 0.24);
  EXPECT_DOUBLE_EQ(idle.offsets[LowTorqueIdle::kAnkles[3]], -0.06);
  EXPECT_DOUBLE_EQ(idle.offsets[0], 0.0);
}

TEST(LowTorqueIdle, HeelRollbackFileStillLoads) {
  std::filesystem::path here(__FILE__);
  const auto path = (here.parent_path() / "../../../../configs/sonic_low_torque_idle_heel.yaml").lexically_normal();
  LowTorqueIdle idle;
  std::string error;
  ASSERT_TRUE(idle.LoadFile(path.string(), error)) << error;
  EXPECT_DOUBLE_EQ(idle.offsets[LowTorqueIdle::kLeftKnee], 0.12);
  EXPECT_DOUBLE_EQ(idle.offsets[LowTorqueIdle::kWaistPitch], -0.08);
  EXPECT_DOUBLE_EQ(idle.offsets[LowTorqueIdle::kAnkles[0]], 0.24);
  EXPECT_DOUBLE_EQ(idle.offsets[0], 0.0);
}

TEST(LowTorqueIdle, RejectsOffsetOutsideEnvelope) {
  const auto path = std::filesystem::temp_directory_path() / "low_torque_bad.yaml";
  {
    std::ofstream file(path);
    file << "ankle_target_offsets_rad: [0.40, 0.0, 0.0, 0.0]\n";
  }
  LowTorqueIdle idle;
  std::string error;
  EXPECT_FALSE(idle.LoadFile(path.string(), error));
  EXPECT_FALSE(idle.loaded);
  std::filesystem::remove(path);

  const auto knee = std::filesystem::temp_directory_path() / "low_torque_knee.yaml";
  {
    std::ofstream file(knee);
    file << "knee_offset_rad: 0.40\n"
         << "ankle_target_offsets_rad: [0.24, 0.06, 0.24, -0.06]\n";
  }
  EXPECT_FALSE(idle.LoadFile(knee.string(), error));
  std::filesystem::remove(knee);

  const auto waist = std::filesystem::temp_directory_path() / "low_torque_waist.yaml";
  {
    std::ofstream file(waist);
    file << "waist_pitch_offset_rad: -0.25\n"
         << "ankle_target_offsets_rad: [0.24, 0.06, 0.24, -0.06]\n";
  }
  EXPECT_FALSE(idle.LoadFile(waist.string(), error));
  std::filesystem::remove(waist);
}

TEST(LowTorqueIdle, TeleopEnterAndExit) {
  LowTorqueIdle idle;
  std::string error;
  ASSERT_TRUE(idle.LoadFile(ShippedConfig(), error)) << error;

  auto in = Settled(0);
  in.planner_idle = false;
  in.planner_block = "请先回到默认站姿";
  in.request = 1;
  auto refused = idle.Step(in);
  EXPECT_TRUE(refused.refused);
  EXPECT_EQ(idle.status().phase, 0);
  EXPECT_EQ(idle.status().ready, 0);

  in.planner_idle = true;
  in.planner_block.clear();
  in.joints_still = false;
  in.request = 1;
  in.dt = 0.02;
  refused = idle.Step(in);
  EXPECT_TRUE(refused.refused);
  EXPECT_NE(refused.event_reason.find("静止"), std::string::npos);

  Settle(idle, in);
  EXPECT_EQ(idle.status().ready, 1);

  in.request = 1;
  in.dt = LowTorqueIdle::kEnterS;
  auto entered = idle.Step(in);
  EXPECT_TRUE(entered.became_active);
  EXPECT_EQ(idle.status().phase, 2);
  EXPECT_EQ(idle.status().ready, 0);
  EXPECT_DOUBLE_EQ(idle.ramp(), 1.0);

  std::array<float, 29> q{};
  idle.Apply(q);
  EXPECT_FLOAT_EQ(q[4], 0.24f);
  EXPECT_FLOAT_EQ(q[5], 0.06f);
  EXPECT_FLOAT_EQ(q[10], 0.24f);
  EXPECT_FLOAT_EQ(q[11], -0.06f);
  EXPECT_FLOAT_EQ(q[3], 0.12f);
  EXPECT_FLOAT_EQ(q[9], 0.12f);
  EXPECT_FLOAT_EQ(q[14], -0.08f);
  EXPECT_FLOAT_EQ(q[0], 0.0f);

  in.request = -1;
  in.dt = LowTorqueIdle::kExitS;
  auto left = idle.Step(in);
  EXPECT_TRUE(left.restored);
  EXPECT_EQ(idle.status().phase, 0);
  EXPECT_DOUBLE_EQ(idle.ramp(), 0.0);
}

TEST(LowTorqueIdle, PushDoesNotReleaseTheHold) {
  LowTorqueIdle idle;
  std::string error;
  ASSERT_TRUE(idle.LoadFile(ShippedConfig(), error));
  auto in = Settled(0);
  Settle(idle, in);
  in.request = 1;
  in.dt = LowTorqueIdle::kEnterS;
  ASSERT_TRUE(idle.Step(in).became_active);

  in.request = 0;
  in.joints_still = false;
  in.dt = 0.2;
  auto pushed = idle.Step(in);
  EXPECT_FALSE(pushed.released);
  EXPECT_FALSE(pushed.restored);
  EXPECT_EQ(idle.status().phase, 2);
  EXPECT_DOUBLE_EQ(idle.ramp(), 1.0);

  in.joints_still = true;
  in.dt = 0.02;
  auto settled = idle.Step(in);
  EXPECT_FALSE(settled.released);
  EXPECT_EQ(idle.status().phase, 2);
}

TEST(LowTorqueIdle, TeleopWalkReleasesTheOffset) {
  LowTorqueIdle idle;
  std::string error;
  ASSERT_TRUE(idle.LoadFile(ShippedConfig(), error));
  auto in = Settled(0);
  Settle(idle, in);
  in.request = 1;
  in.dt = LowTorqueIdle::kEnterS;
  ASSERT_TRUE(idle.Step(in).became_active);

  in.request = 0;
  in.planner_idle = false;
  in.planner_block = "请将摇杆回中并保持站立";
  in.dt = 0.02;
  auto released = idle.Step(in);
  EXPECT_TRUE(released.released);
  EXPECT_LT(idle.ramp(), 1.0);
  EXPECT_EQ(idle.status().phase, 3);

  in.dt = LowTorqueIdle::kExitS;
  auto done = idle.Step(in);
  EXPECT_TRUE(done.restored);
  EXPECT_EQ(idle.status().phase, 0);
}

TEST(LowTorqueIdle, InferPauseAndResetThenEnter) {
  LowTorqueIdle idle;
  std::string error;
  ASSERT_TRUE(idle.LoadFile(ShippedConfig(), error));
  auto in = Settled(1);
  Settle(idle, in);

  in.paused = true;
  in.request = 1;
  in.dt = 0.02;
  auto paused = idle.Step(in);
  EXPECT_TRUE(paused.refused);
  EXPECT_NE(paused.event_reason.find("暂停"), std::string::npos);
  EXPECT_EQ(idle.ramp(), 0.0);

  in.paused = false;
  in.vla_accepted = true;
  in.request = 1;
  auto streaming = idle.Step(in);
  EXPECT_TRUE(streaming.refused);
  EXPECT_NE(streaming.event_reason.find("重置姿态"), std::string::npos);

  in.vla_accepted = false;
  in.token_smoothing = true;
  in.request = 1;
  auto smoothing = idle.Step(in);
  EXPECT_TRUE(smoothing.refused);
  EXPECT_NE(smoothing.event_reason.find("尚未完成"), std::string::npos);

  in.token_smoothing = false;
  in.request = 0;
  Settle(idle, in);
  EXPECT_EQ(idle.status().ready, 1);
  in.request = 1;
  in.dt = LowTorqueIdle::kEnterS;
  EXPECT_TRUE(idle.Step(in).became_active);
  EXPECT_EQ(idle.status().phase, 2);

  in.request = 0;
  in.vla_accepted = true;
  in.dt = 0.02;
  EXPECT_TRUE(idle.Step(in).released);
  EXPECT_EQ(idle.status().phase, 3);
}

TEST(LowTorqueIdle, DaggerIsRejected) {
  LowTorqueIdle idle;
  std::string error;
  ASSERT_TRUE(idle.LoadFile(ShippedConfig(), error));
  auto in = Settled(2);
  Settle(idle, in);
  in.request = 1;
  auto result = idle.Step(in);
  EXPECT_TRUE(result.refused);
  EXPECT_EQ(idle.status().ready, 0);
  EXPECT_EQ(idle.ramp(), 0.0);
}
