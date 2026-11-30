#!/usr/bin/env bash
# Foreground RealSense connectivity test for a G1 terminal.
# Same environment as teleop_realsense.service / start_realsense.sh.
# Stops the systemd unit first so TCP 5555 is free, then runs the relay
# in this terminal with unbuffered logs. Ctrl-C stops the test and leaves
# the systemd unit stopped.
set -eo pipefail

source /home/unitree/unitree_ros2/setup.sh

port="${REALSENSE_PORT:-5555}"
case "${1:-}" in
    --help|-h)
        echo "Usage: bash /home/unitree/Projects/teleop_bridge/robot/test_realsense.sh [PORT]"
        echo "Run this in a G1 terminal. Logs stay on this terminal."
        echo "Default TCP control port: 5555, or REALSENSE_PORT."
        echo "Host sends {\"cmd\":\"start\",\"udp_port\":5556} to tcp://<G1 address>:PORT."
        echo "Stops teleop_realsense.service for the duration of the test."
        exit 0 ;;
    "") ;;
    --*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) port="$1" ;;
esac
(( $# <= 1 )) || { echo "Expected at most one argument." >&2; exit 2; }
fail() { echo "ERROR: $*" >&2; exit 1; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] ||
    fail "Run this on the G1 onboard computer (ARM64 Linux)."
[[ "$port" =~ ^[0-9]+$ ]] && (( port >= 1 && port <= 65535 )) ||
    fail "Port must be an integer from 1 to 65535: $port"

robot_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
package_parent="$(cd "$robot_dir/.." && pwd)"
venv="${EGH_ROBOT_VENV:-$package_parent/.venv-robot}"
python="$venv/bin/python"
relay="$robot_dir/realsense.py"
[[ -x "$python" ]] || fail "Run compare/bridge/install_robot_bridge.sh first: missing $python"
[[ -f "$relay" ]] || fail "Repository RealSense relay is missing: $relay"

if systemctl is-active --quiet teleop_realsense.service; then
    echo "Stopping teleop_realsense.service so this process can bind :${port}"
    sudo systemctl stop teleop_realsense.service
fi

set +u
source "$venv/bin/activate"
set -u

export PYTHONPATH="$package_parent${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$package_parent"

echo "Testing $relay. TCP control on 0.0.0.0:${port}."
echo "target=none and tx 0Hz means no host has sent start yet."
echo "A host must connect to tcp://<this-robot>:${port} with {\"cmd\":\"start\",\"udp_port\":5556}."
echo "Ctrl-C stops this test. teleop_realsense.service stays stopped."
exec "$python" -u -m robot.realsense --port "$port"
