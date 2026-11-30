#!/usr/bin/env bash
# Start or stop the onboard camera relay. Start returns while the camera keeps running.
# Usage: bash start_camera.sh realsense|stereo|stereo_left|stop
# The TCP control port comes from bridge_config.json camera.port.
set -euo pipefail

camera="${1:-}"
log=/tmp/onboardmimic-camera-relay.log
pidfile=/tmp/onboardmimic-camera-relay.pid
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config="$here/bridge_config.json"

stop_previous() {
    [[ -f "$pidfile" ]] || return 0
    local old
    old="$(tr -cd '0-9' < "$pidfile" || true)"
    [[ -n "$old" ]] || return 0
    [[ -r "/proc/${old}/cmdline" ]] || return 0
    if ! tr '\0' ' ' < "/proc/${old}/cmdline" | grep -q 'camera.py'; then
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

if [[ "$camera" == "stop" ]]; then
    stop_previous
    rm -f "$pidfile"
    exit 0
fi
case "$camera" in
    realsense|stereo|stereo_left) ;;
    *)
        echo "camera must be realsense, stereo, or stereo_left" >&2
        exit 2
        ;;
esac

cfg="$(python3 "$here/net_config.py" --config "$config" --side robot)"
eval "$cfg"

stop_previous
: > "$log"

# The wrapper execs python, so the recorded pid remains the camera process.
nohup bash -c '
set -e
set +u
source "$1/env.bash"
cd "$1"
exec python -u camera.py --camera "$2" --port "$3"
' bash "$here" "$camera" "$CAMERA_PORT" > "$log" 2>&1 < /dev/null &
echo $! > "$pidfile"

sleep 1
if ! kill -0 "$(tr -cd '0-9' < "$pidfile")" 2>/dev/null; then
    echo "camera relay exited during startup" >&2
    tail -n 40 "$log" >&2 || true
    exit 1
fi
