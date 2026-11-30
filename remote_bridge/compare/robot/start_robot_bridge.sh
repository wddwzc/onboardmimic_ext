#!/usr/bin/env bash
# Start the onboard ZMQ-ROS 2 bridge.
# Loads /home/unitree/Projects/teleop_bridge/robot, not an older copy in site-packages.
# Does not start SONIC, the hand driver, or the camera relay.
# Does not release the current motion mode. A command is written to the robot
# only if some other client publishes to port 5561.
set -eo pipefail

source /home/unitree/unitree_ros2/setup.sh

interface="${UNITREE_NETWORK_INTERFACE:-enP8p1s0}"
case "${1:-}" in
    --help|-h)
        echo "Usage: bash compare/bridge/robot/start_robot_bridge.sh [NETWORK_INTERFACE]"
        echo "On the robot: bash /home/unitree/Projects/teleop_bridge/robot/start_robot_bridge.sh [NETWORK_INTERFACE]"
        echo "Default interface: enP8p1s0, or UNITREE_NETWORK_INTERFACE."
        echo "The interface must be the one attached to the motion computer, not WiFi."
        echo "Runs robot/bridge.py. Dex3 hand topics stay enabled. Does not start SONIC."
        exit 0 ;;
    "") ;;
    --*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) interface="$1" ;;
esac
(( $# <= 1 )) || { echo "Expected at most one argument." >&2; exit 2; }
fail() { echo "ERROR: $*" >&2; exit 1; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] ||
    fail "The bridge runs on the G1 onboard computer (ARM64 Linux)."

robot_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
package_parent="$(cd "$robot_dir/.." && pwd)"
if [[ -n "${EGH_ROS_SETUP:-}" ]]; then
    ros_setup="$EGH_ROS_SETUP"
elif [[ -f /opt/ros/foxy/setup.bash ]]; then
    ros_setup=/opt/ros/foxy/setup.bash
elif [[ -f /opt/ros/humble/setup.bash ]]; then
    ros_setup=/opt/ros/humble/setup.bash
else
    fail "Install ROS 2 Foxy or Humble first, or set EGH_ROS_SETUP."
fi
venv="${EGH_ROBOT_VENV:-$package_parent/.venv-robot}"
workspace_setup="$venv/ros_ws/install/setup.bash"
python="$venv/bin/python"
bridge="$robot_dir/bridge.py"
[[ -f "$ros_setup" ]] || fail "ROS 2 setup is missing: $ros_setup"
[[ -f "$workspace_setup" ]] || fail "Run compare/bridge/install_robot_bridge.sh first: missing $workspace_setup"
[[ -x "$python" ]] || fail "Run compare/bridge/install_robot_bridge.sh first: missing $python"
[[ -f "$bridge" ]] || fail "Repository bridge is missing: $bridge"
ip link show "$interface" >/dev/null 2>&1 || fail "Network interface not found: $interface"

# ROS setup scripts are not compatible with bash nounset.
set +u
source "$ros_setup"
source "$workspace_setup"
source "$venv/bin/activate"
set -u

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export UNITREE_NETWORK_INTERFACE="$interface"
export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"${interface}\" priority=\"default\" multicast=\"default\" /></Interfaces></General></Domain></CycloneDDS>"
# Parent of this directory is the import root: robot/bridge.py and robot/wire.py.
export PYTHONPATH="$package_parent${PYTHONPATH:+:$PYTHONPATH}"

echo "Starting $bridge on ${interface}. State port 5560. Dex3 enabled. Motion mode will not be released."
exec "$python" -m robot.bridge --enable-control --no-release-mode
