#!/usr/bin/env bash
# Start or stop remote_bridge/robot/bridge.py. Start returns while the bridge keeps running.
# Usage: bash start_bridge.sh start|stop
# Ports and the UDP target (network.pc_ip) come from bridge_config.json next to this script.
set -euo pipefail

action="${1:-}"
log=/tmp/onboardmimic-state-bridge.log
pidfile=/tmp/onboardmimic-state-bridge.pid
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config="$here/bridge_config.json"

stop_previous() {
    [[ -f "$pidfile" ]] || return 0
    local old
    old="$(tr -cd '0-9' < "$pidfile" || true)"
    [[ -n "$old" ]] || return 0
    [[ -r "/proc/${old}/cmdline" ]] || return 0
    if ! tr '\0' ' ' < "/proc/${old}/cmdline" | grep -q 'bridge.py'; then
        return 0
    fi
    kill "$old" 2>/dev/null || return 0
    local _attempt
    for _attempt in 1 2 3 4 5 6 7 8 9 10; do
        kill -0 "$old" 2>/dev/null || return 0
        sleep 0.2
    done
    kill -9 "$old" 2>/dev/null || true
    sleep 0.2
}

if [[ "$action" == "stop" ]]; then
    stop_previous
    rm -f "$pidfile"
    exit 0
fi
if [[ "$action" != "start" ]]; then
    echo "usage: bash start_bridge.sh start|stop" >&2
    exit 2
fi

cfg="$(python3 "$here/net_config.py" --config "$config" --side robot)"
eval "$cfg"

stop_previous
: > "$log"

# MotionSwitcher opens CycloneDDS in this process. rclpy then cannot create
# its own domain ("Precondition Not Met") and the bridge exits. Release stays
# with the console's connect step, matching start_robot_bridge.sh.
# UDP state goes to network.pc_ip.
args=(python -u bridge.py --enable-control --no-release-mode --state-port "$STATE_PORT" --cmd-port "$CMD_PORT" --udp-port "$UDP_PORT" --lowstate-udp-port "$LOWSTATE_UDP_PORT")
if [[ -n "$PC_IP" ]]; then
    args+=(--udp-target "$PC_IP")
fi
if [[ "$WUJI_ENABLED" == "1" ]]; then
    args+=(--enable-wuji --wuji-cmd-port "$WUJI_CMD_PORT")
fi

# The wrapper execs python, so the recorded pid remains the bridge process.
nohup bash -c '
set -e
set +u
here="$1"
shift
source "$here/env.bash"
cd "$here"
exec "$@"
' bash "$here" "${args[@]}" > "$log" 2>&1 < /dev/null &
echo $! > "$pidfile"

pid="$(tr -cd '0-9' < "$pidfile")"
for _attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "state bridge exited during startup" >&2
        tail -n 40 "$log" >&2 || true
        exit 1
    fi
    if grep -q "Failed to initialize" "$log" 2>/dev/null; then
        echo "state bridge exited during startup" >&2
        tail -n 40 "$log" >&2 || true
        exit 1
    fi
    if grep -q "ROS2 node initialized" "$log" 2>/dev/null; then
        exit 0
    fi
    sleep 0.5
done
