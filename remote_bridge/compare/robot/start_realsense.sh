#!/usr/bin/env bash
# Start the onboard RealSense relay: TCP control, UDP images.
# Loads /home/unitree/Projects/teleop_bridge/robot, not an older copy in site-packages.
# Does not start the state bridge, SONIC, or the hand driver.
# Does not source ROS or set CycloneDDS.
set -eo pipefail

source /home/unitree/unitree_ros2/setup.sh

port="${REALSENSE_PORT:-5555}"
case "${1:-}" in
    --help|-h)
        echo "Usage: bash compare/bridge/robot/start_realsense.sh [PORT]"
        echo "On the robot: bash /home/unitree/Projects/teleop_bridge/robot/start_realsense.sh [PORT]"
        echo "Default TCP control port: 5555, or REALSENSE_PORT."
        echo "Host sends {\"cmd\":\"start\",\"udp_port\":5556} to tcp://<G1 address>:PORT."
        echo "JPEG and PNG frames are UDP fragments sent back to that host."
        echo "Runs robot/realsense.py from the teleop_bridge tree."
        exit 0 ;;
    "") ;;
    --*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) port="$1" ;;
esac
(( $# <= 1 )) || { echo "Expected at most one argument." >&2; exit 2; }
fail() { echo "ERROR: $*" >&2; exit 1; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] ||
    fail "The RealSense relay runs on the G1 onboard computer (ARM64 Linux)."
[[ "$port" =~ ^[0-9]+$ ]] && (( port >= 1 && port <= 65535 )) ||
    fail "Port must be an integer from 1 to 65535: $port"

robot_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
package_parent="$(cd "$robot_dir/.." && pwd)"
venv="${EGH_ROBOT_VENV:-$package_parent/.venv-robot}"
python="$venv/bin/python"
relay="$robot_dir/realsense.py"
[[ -x "$python" ]] || fail "Run compare/bridge/install_robot_bridge.sh first: missing $python"
[[ -f "$relay" ]] || fail "Repository RealSense relay is missing: $relay"

# venv activate is not compatible with bash nounset.
set +u
source "$venv/bin/activate"
set -u

# Parent of this directory is the import root: robot/realsense.py.
# The venv may put an older installed copy of this package on the path.
export PYTHONPATH="$package_parent${PYTHONPATH:+:$PYTHONPATH}"

echo "Starting $relay. TCP control on 0.0.0.0:${port}. UDP images after start."
exec "$python" -m robot.realsense --port "$port"
