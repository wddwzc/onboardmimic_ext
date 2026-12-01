#include <gtest/gtest.h>

#include "../include/maintenance_mode.hpp"

#include <filesystem>
#include <fstream>
#include <string>

namespace {

std::filesystem::path ConfigDir() {
  std::filesystem::path here(__FILE__);
  return (here.parent_path() / "../../../../configs").lexically_normal();
}

std::string OffsetConfig() { return (ConfigDir() / "sonic_low_torque_idle.yaml").string(); }

std::string PoseConfig() { return (ConfigDir() / "maintenance_poses.yaml").string(); }

std::string FoldCsv() { return (ConfigDir() / "maintenance_fold.csv").string(); }

std::string GainConfig() { return (ConfigDir() / "maintenance_gains.yaml").string(); }

std::array<double, 29> Pose(double knee) {
  std::array<double, 29> q{};
  q[LowTorqueIdle::kLeftKnee] = knee;
  q[LowTorqueIdle::kRightKnee] = knee;
  return q;
}

std::string WritePoses(const std::array<double, 29>& stand, const std::array<double, 29>& squat) {
  const auto path = std::filesystem::temp_directory_path() / "maintenance_poses_test.yaml";
  std::ofstream file(path);
  auto write = [&](const char* key, const std::array<double, 29>& q) {
    file << key << ": [";
    for (int i = 0; i < 29; ++i) {
      if (i) file << ", ";
      file << q[i];
    }
    file << "]\n";
  };
  write("squat_q", squat);
  write("low_torque_stand_q", stand);
  return path.string();
}

MaintenanceMode::Input HoldInput(const std::array<double, 29>& q) {
  MaintenanceMode::Input in;
  in.control_started = true;
  in.planner_idle = true;
  in.joints_still = true;
  in.q_valid = true;
  in.q = q;
  in.dt = 0.25;
  return in;
}

void EnterLowTorque(MaintenanceMode& mode, const std::array<double, 29>& q) {
  auto in = HoldInput(q);
  mode.Step(in);
  mode.Request(MaintenanceMode::Action::EnterLow);
  in.dt = LowTorqueIdle::kEnterS;
  mode.Step(in);
}

}  // namespace

TEST(MaintenanceMode, ShippedFoldPoseLoadsAndKeepsStandBoot) {
  MaintenanceMode mode;
  std::string error;
  ASSERT_TRUE(mode.LoadOffsets(OffsetConfig(), error)) << error;
  ASSERT_TRUE(mode.LoadPoses(PoseConfig(), error)) << error;
  std::array<double, 29> measured{};
  for (int i = 0; i < 29; ++i) measured[i] = default_angles[i];
  mode.SelectBoot(measured);
  EXPECT_TRUE(mode.UsesStandInit());

  MaintenanceMode folded;
  ASSERT_TRUE(folded.LoadOffsets(OffsetConfig(), error)) << error;
  ASSERT_TRUE(folded.LoadPoses(PoseConfig(), error)) << error;
  ASSERT_TRUE(folded.LoadTracks(FoldCsv(), error)) << error;
  const auto stand = folded.stand_template();
  const auto squat = folded.squat_template();
  auto far = stand;
  far[LowTorqueIdle::kLeftKnee] += 0.4;
  far[LowTorqueIdle::kRightKnee] += 0.4;
  auto in = HoldInput(far);
  folded.Request(MaintenanceMode::Action::Squat);
  folded.Step(in);
  EXPECT_NE(folded.phase(), MaintenanceMode::kSquatting);

  EnterLowTorque(folded, far);
  ASSERT_EQ(folded.phase(), MaintenanceMode::kLowHold);
  in = HoldInput(far);
  folded.Request(MaintenanceMode::Action::Squat);
  folded.Step(in);
  EXPECT_EQ(folded.phase(), MaintenanceMode::kSquatting);
  in.dt = folded.arm_to_fold_duration() * 0.5;
  folded.Step(in);
  const float mid_knee = folded.Command().q_target[LowTorqueIdle::kLeftKnee];
  EXPECT_LT(mid_knee, static_cast<float>(far[LowTorqueIdle::kLeftKnee]) - 0.05f);
  EXPECT_GT(mid_knee, 0.85f);
  EXPECT_LT(std::abs(folded.Command().q_target[21]), 0.5f);
  EXPECT_GT(std::abs(folded.Command().q_target[18] - far[18]), 0.05);
  in.dt = folded.arm_to_fold_duration();
  folded.Step(in);
  EXPECT_EQ(folded.phase(), MaintenanceMode::kSquatting);
  EXPECT_GT(std::abs(folded.Command().q_target[LowTorqueIdle::kLeftKnee] - stand[LowTorqueIdle::kLeftKnee]), 0.02);
  in.dt = folded.fold_duration();
  folded.Step(in);
  EXPECT_EQ(folded.phase(), MaintenanceMode::kSquatHold);
  EXPECT_NEAR(folded.Command().q_target[LowTorqueIdle::kLeftKnee], squat[LowTorqueIdle::kLeftKnee], 1e-3);
  EXPECT_NEAR(folded.Command().q_target[18], 2.01f, 0.05);
  EXPECT_NEAR(folded.Command().q_target[25], 2.01f, 0.05);
  EXPECT_NEAR(folded.Command().q_target[17], -1.57f, 0.05);
  EXPECT_NEAR(folded.Command().q_target[24], 1.57f, 0.05);
  EXPECT_NEAR(folded.Command().q_target[21], 0.0f, 1e-3);
}

TEST(MaintenanceMode, SquatRelaxRecoverDoesNotRise) {
  MaintenanceMode mode;
  std::string error;
  ASSERT_TRUE(mode.LoadOffsets(OffsetConfig(), error)) << error;
  ASSERT_TRUE(mode.LoadPoses(PoseConfig(), error)) << error;
  ASSERT_TRUE(mode.LoadTracks(FoldCsv(), error)) << error;
  const auto stand = mode.stand_template();
  const auto squat = mode.squat_template();
  EnterLowTorque(mode, stand);
  ASSERT_EQ(mode.phase(), MaintenanceMode::kLowHold);

  auto in = HoldInput(stand);
  mode.Request(MaintenanceMode::Action::Squat);
  mode.Step(in);
  in.dt = mode.arm_to_fold_duration() + mode.fold_duration();
  mode.Step(in);
  EXPECT_EQ(mode.phase(), MaintenanceMode::kSquatHold);

  mode.Request(MaintenanceMode::Action::Relax);
  in.dt = 2.0;
  mode.Step(in);
  EXPECT_EQ(mode.phase(), MaintenanceMode::kRelaxed);
  EXPECT_FLOAT_EQ(mode.Command().kp[LowTorqueIdle::kLeftKnee], 0.0f);

  mode.Request(MaintenanceMode::Action::Recover);
  in.q = squat;
  in.q[0] += 0.1;
  in.dt = 3.0;
  mode.Step(in);
  EXPECT_EQ(mode.phase(), MaintenanceMode::kSquatHold);
  EXPECT_NE(mode.phase(), MaintenanceMode::kRising);
  EXPECT_NEAR(mode.Command().kp[LowTorqueIdle::kLeftKnee], kps[LowTorqueIdle::kLeftKnee], 1e-2);

  mode.Request(MaintenanceMode::Action::Rise);
  in.q = squat;
  in.joints_still = true;
  in.dt = mode.prepare_duration();
  mode.Step(in);
  EXPECT_EQ(mode.phase(), MaintenanceMode::kRising);
  EXPECT_GT(mode.Command().q_target[LowTorqueIdle::kLeftKnee], 1.5f);
  in.dt = mode.rise_duration();
  mode.Step(in);
  EXPECT_EQ(mode.phase(), MaintenanceMode::kRising);
  in.dt = mode.arm_to_low_duration();
  mode.Step(in);
  EXPECT_EQ(mode.phase(), MaintenanceMode::kLowHold);
  EXPECT_FALSE(mode.OwnsCommand());
  EXPECT_NEAR(mode.Command().q_target[LowTorqueIdle::kLeftKnee], stand[LowTorqueIdle::kLeftKnee], 1e-2);
  EXPECT_NEAR(mode.Command().q_target[18], stand[18], 0.05);
}

TEST(MaintenanceMode, BootPoseIsChosenBeforeLaunch) {
  const auto stand = Pose(0.2);
  const auto squat = Pose(1.5);
  const auto poses = WritePoses(stand, squat);
  const auto boot = std::filesystem::temp_directory_path() / "maintenance_boot_test.yaml";
  std::array<double, 29> moving{};
  moving[0] = 1.0;
  std::string error;

  MaintenanceMode standing;
  ASSERT_TRUE(standing.LoadPoses(poses, error));
  standing.SelectBoot(squat);
  EXPECT_TRUE(standing.UsesStandInit());

  {
    std::ofstream file(boot);
    file << "boot_pose: squat\n";
  }
  MaintenanceMode folded;
  ASSERT_TRUE(folded.LoadPoses(poses, error));
  ASSERT_TRUE(folded.LoadBootPose(boot.string(), error)) << error;
  folded.SelectBoot(stand);
  EXPECT_FALSE(folded.UsesStandInit());
  MotorCommand cmd;
  EXPECT_FALSE(folded.BootCommand(stand, moving, 1.5, cmd));
  EXPECT_EQ(folded.phase(), MaintenanceMode::kSquatting);
  EXPECT_NEAR(cmd.q_target[LowTorqueIdle::kLeftKnee], 0.85f, 1e-3);
  EXPECT_NEAR(cmd.kp[LowTorqueIdle::kLeftKnee], kps[LowTorqueIdle::kLeftKnee] * 0.5f, 1e-2);
  EXPECT_NEAR(cmd.kd[LowTorqueIdle::kLeftKnee], kds[LowTorqueIdle::kLeftKnee] * 0.5f, 1e-2);
  EXPECT_TRUE(folded.BootCommand(stand, moving, 1.5, cmd));
  EXPECT_EQ(folded.phase(), MaintenanceMode::kSquatHold);
  EXPECT_NEAR(cmd.q_target[LowTorqueIdle::kLeftKnee], 1.5f, 1e-3);
  EXPECT_NEAR(cmd.kp[LowTorqueIdle::kLeftKnee], kps[LowTorqueIdle::kLeftKnee], 1e-2);

  {
    std::ofstream file(boot);
    file << "boot_pose: stand\n";
  }
  MaintenanceMode chosen;
  ASSERT_TRUE(chosen.LoadPoses(poses, error));
  ASSERT_TRUE(chosen.LoadBootPose(boot.string(), error)) << error;
  chosen.SelectBoot(squat);
  EXPECT_TRUE(chosen.UsesStandInit());

  MaintenanceMode missing_template;
  ASSERT_TRUE(missing_template.LoadBootPose(boot.string(), error)) << error;
  {
    std::ofstream file(boot);
    file << "boot_pose: squat\n";
  }
  ASSERT_TRUE(missing_template.LoadBootPose(boot.string(), error)) << error;
  missing_template.SelectBoot(stand);
  EXPECT_TRUE(missing_template.UsesStandInit());
  std::filesystem::remove(poses);
  std::filesystem::remove(boot);
}

TEST(MaintenanceMode, SquatUsesMaintenanceGains) {
  MaintenanceMode mode;
  std::string error;
  ASSERT_TRUE(mode.LoadOffsets(OffsetConfig(), error)) << error;
  ASSERT_TRUE(mode.LoadPoses(PoseConfig(), error)) << error;
  ASSERT_TRUE(mode.LoadTracks(FoldCsv(), error)) << error;
  ASSERT_TRUE(mode.LoadGains(GainConfig(), error)) << error;
  const auto stand = mode.stand_template();
  EnterLowTorque(mode, stand);
  ASSERT_EQ(mode.phase(), MaintenanceMode::kLowHold);

  auto in = HoldInput(stand);
  mode.Request(MaintenanceMode::Action::Squat);
  mode.Step(in);
  in.dt = mode.arm_to_fold_duration() + mode.fold_duration() * 0.5;
  mode.Step(in);
  EXPECT_FLOAT_EQ(mode.Command().kp[0], 150.0f);
  EXPECT_FLOAT_EQ(mode.Command().kp[LowTorqueIdle::kLeftKnee], 200.0f);
  EXPECT_FLOAT_EQ(mode.Command().kp[LowTorqueIdle::kAnkles[0]], 180.0f);
  EXPECT_FLOAT_EQ(mode.Command().kd[LowTorqueIdle::kAnkles[0]], 10.0f);
  EXPECT_FLOAT_EQ(mode.Command().kd[5], kds[5]);
  EXPECT_FLOAT_EQ(mode.Command().kp[LowTorqueIdle::kWaistPitch], 250.0f);
  EXPECT_FLOAT_EQ(mode.Command().kp[18], kps[18]);
  EXPECT_FLOAT_EQ(mode.Command().kd[LowTorqueIdle::kLeftKnee], kds[LowTorqueIdle::kLeftKnee]);

  const auto bad = std::filesystem::temp_directory_path() / "maintenance_gains_bad.yaml";
  {
    std::ofstream file(bad);
    file << "lower_body_kp: [150, 150]\n";
  }
  MaintenanceMode fallback;
  EXPECT_FALSE(fallback.LoadGains(bad.string(), error));
  EXPECT_DOUBLE_EQ(fallback.Kp(LowTorqueIdle::kLeftKnee), kps[LowTorqueIdle::kLeftKnee]);
  std::filesystem::remove(bad);
}

TEST(MaintenanceMode, SquatBootRiseHandsMotorsBack) {
  const auto boot = std::filesystem::temp_directory_path() / "maintenance_boot_rise.yaml";
  {
    std::ofstream file(boot);
    file << "boot_pose: squat\n";
  }
  MaintenanceMode mode;
  std::string error;
  ASSERT_TRUE(mode.LoadOffsets(OffsetConfig(), error)) << error;
  ASSERT_TRUE(mode.LoadPoses(PoseConfig(), error)) << error;
  ASSERT_TRUE(mode.LoadTracks(FoldCsv(), error)) << error;
  ASSERT_TRUE(mode.LoadBootPose(boot.string(), error)) << error;
  const auto squat = mode.squat_template();
  mode.SelectBoot(squat);
  ASSERT_FALSE(mode.UsesStandInit());
  MotorCommand cmd;
  std::array<double, 29> still{};
  ASSERT_TRUE(mode.BootCommand(squat, still, 3.0, cmd));
  ASSERT_EQ(mode.phase(), MaintenanceMode::kSquatHold);
  EXPECT_TRUE(mode.OwnsCommand());

  auto in = HoldInput(squat);
  in.planner_idle = false;
  in.planner_block = "Planner 尚未运行";
  mode.Request(MaintenanceMode::Action::Rise);
  mode.Step(in);
  EXPECT_EQ(mode.phase(), MaintenanceMode::kSquatHold);
  EXPECT_NE(mode.reason().find("Planner"), std::string::npos);
  mode.Step(in);
  EXPECT_NE(mode.reason().find("Planner"), std::string::npos);

  in.planner_idle = true;
  in.planner_block.clear();
  mode.Request(MaintenanceMode::Action::Rise);
  mode.Step(in);
  ASSERT_EQ(mode.phase(), MaintenanceMode::kRising);
  in.dt = mode.prepare_duration() + mode.rise_duration();
  mode.Step(in);
  EXPECT_EQ(mode.phase(), MaintenanceMode::kRising);
  in.dt = mode.arm_to_low_duration();
  mode.Step(in);
  EXPECT_EQ(mode.phase(), MaintenanceMode::kLowHold);
  EXPECT_FALSE(mode.OwnsCommand());
  std::filesystem::remove(boot);
}
