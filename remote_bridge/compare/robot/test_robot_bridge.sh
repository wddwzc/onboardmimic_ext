#!/usr/bin/env bash
# Foreground robot-bridge connectivity test for a G1 terminal.
# Same environment as teleop_robot_bridge.service / start_robot_bridge.sh.
# Stops the systemd unit first so ports 5560 and 5561 are free, then runs
# the bridge in this terminal with unbuffered logs. Ctrl-C stops the test
# and leaves the systemd unit stopped.
set -eo pipefail

source /home/unitree/unitree_ros2/setup.sh

interface="${UNITREE_NETWORK_INTERFACE:-enP8p1s0}"
case "${1:-}" in
    --help|-h)
        echo "Usage: bash /home/unitree/Projects/teleop_bridge/robot/test_robot_bridge.sh [NETWORK_INTERFACE]"
        echo "Run this in a G1 terminal. Logs stay on this terminal."
        echo "Default interface: enP8p1s0, or UNITREE_NETWORK_INTERFACE."
        echo "The interface must be the one attached to the motion computer, not WiFi."
        echo "Stops teleop_robot_bridge.service for the duration of the test."
        exit 0 ;;
    "") ;;
    --*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) interface="$1" ;;
esac
(( $# <= 1 )) || { echo "Expected at most one argument." >&2; exit 2; }
fail() { echo "ERROR: $*" >&2; exit 1; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] ||
    fail "Run this on the G1 onboard computer (ARM64 Linux)."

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

if systemctl is-active --quiet teleop_robot_bridge.service; then
    echo "Stopping teleop_robot_bridge.service so this process can bind :5560 and :5561"
    sudo systemctl stop teleop_robot_bridge.service
fi

set +u
source "$ros_setup"
source "$workspace_setup"
source "$venv/bin/activate"
set -u

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export UNITREE_NETWORK_INTERFACE="$interface"
export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"${interface}\" priority=\"default\" multicast=\"default\" /></Interfaces></General></Domain></CycloneDDS>"
export PYTHONPATH="$package_parent${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$package_parent"

echo "Testing $bridge on ${interface}. State port 5560, command port 5561."
echo "state_tx above 0Hz means DDS on this interface is receiving robot state."
echo "cmd_rx stays 0Hz until a host connects to tcp://<this-robot>:5561."
echo "Ctrl-C stops this test. teleop_robot_bridge.service stays stopped."
exec "$python" -u -m robot.bridge --enable-control --no-release-mode
