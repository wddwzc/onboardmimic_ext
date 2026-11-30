#!/usr/bin/env bash
# Sync compare/bridge/robot to the G1 and restart the onboard systemd services.
# Does not build .venv-robot and does not install ROS 2.
# --stop only stops the two onboard services.
set -eo pipefail

remote_user="${EGH_REMOTE_USER:-unitree}"
remote_host="${EGH_REMOTE_HOST:-192.168.0.233}"
remote_dir="${EGH_REMOTE_DIR:-/home/unitree/Projects/teleop_bridge}"
ssh_target="${remote_user}@${remote_host}"
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=8 -o ConnectionAttempts=1)

action=start
case "${1:-}" in
    --help|-h)
        echo "Usage: bash compare/bridge/start_robot_bridge.sh [--stop]"
        echo "  (no args)  sync compare/bridge/robot to ${ssh_target}:${remote_dir}/robot"
        echo "             restart teleop_realsense.service and teleop_robot_bridge.service,"
        echo "             then print their journals"
        echo "  --stop     stop teleop_realsense.service and teleop_robot_bridge.service"
        echo "Requires compare/bridge/install_robot_bridge.sh to have built .venv-robot."
        echo "Override with EGH_REMOTE_USER, EGH_REMOTE_HOST, EGH_REMOTE_DIR."
        exit 0 ;;
    --stop) action=stop ;;
    "") ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
(( $# <= 1 )) || { echo "Expected at most one option." >&2; exit 2; }

if [[ "$action" == stop ]]; then
    command -v ssh >/dev/null || { echo "ERROR: ssh is required on this machine" >&2; exit 1; }
    if ! ssh "${ssh_opts[@]}" "$ssh_target" 'echo ok' >/dev/null; then
        echo "ERROR: cannot ssh $ssh_target (BatchMode). ssh-copy-id first." >&2
        exit 1
    fi
    echo "Stopping services on $ssh_target"
    ssh "${ssh_opts[@]}" "$ssh_target" bash -s <<'EOF'
set -eo pipefail
if ! sudo -n true; then
    echo "ERROR: passwordless sudo is required (sudo -n failed)." >&2
    exit 1
fi
sudo -n systemctl stop teleop_realsense.service teleop_robot_bridge.service
echo "teleop_realsense.service: $(systemctl is-active teleop_realsense.service || true)"
echo "teleop_robot_bridge.service: $(systemctl is-active teleop_robot_bridge.service || true)"
echo "----- teleop_realsense.service / teleop_robot_bridge.service -----"
sudo -n journalctl -u teleop_realsense.service -u teleop_robot_bridge.service -n 40 --no-pager
EOF
    exit
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
robot_src="$script_dir/robot"
[[ -f "$robot_src/bridge.py" && -f "$robot_src/realsense.py" ]] || {
    echo "ERROR: robot package is missing under $robot_src" >&2
    exit 1
}
[[ -f "$robot_src/start_realsense.sh" && -f "$robot_src/start_robot_bridge.sh" ]] || {
    echo "ERROR: onboard launchers are missing under $robot_src" >&2
    exit 1
}
[[ -f "$robot_src/teleop_realsense.service" && -f "$robot_src/teleop_robot_bridge.service" ]] || {
    echo "ERROR: systemd units are missing under $robot_src" >&2
    exit 1
}
command -v rsync >/dev/null || { echo "ERROR: rsync is required on this machine" >&2; exit 1; }
command -v ssh >/dev/null || { echo "ERROR: ssh is required on this machine" >&2; exit 1; }

if ! ssh "${ssh_opts[@]}" "$ssh_target" 'echo ok' >/dev/null; then
    echo "ERROR: cannot ssh $ssh_target (BatchMode). ssh-copy-id first." >&2
    exit 1
fi

echo "Checking $ssh_target:$remote_dir/.venv-robot and ROS 2"
if ! ssh "${ssh_opts[@]}" "$ssh_target" \
    "test -x $(printf '%q' "$remote_dir/.venv-robot/bin/python") && { test -f /opt/ros/foxy/setup.bash || test -f /opt/ros/humble/setup.bash; }"; then
    echo "ERROR: onboard venv or ROS 2 (Foxy or Humble) is missing on $ssh_target." >&2
    echo "Run: bash compare/bridge/install_robot_bridge.sh" >&2
    exit 1
fi

echo "Syncing $robot_src/ -> ${ssh_target}:${remote_dir}/robot/"
ssh "${ssh_opts[@]}" "$ssh_target" "mkdir -p $(printf '%q' "$remote_dir")"
rsync -a --delete \
    -e "ssh ${ssh_opts[*]}" \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude '.venv-robot/' \
    "$robot_src/" "${ssh_target}:${remote_dir}/robot/"

echo "Installing units and restarting services on $ssh_target"
ssh "${ssh_opts[@]}" "$ssh_target" \
    "REMOTE_DIR=$(printf '%q' "$remote_dir") bash -s" <<'EOF'
set -eo pipefail
fail() { echo "ERROR: $*" >&2; exit 1; }
chmod +x \
    "$REMOTE_DIR/robot/start_realsense.sh" \
    "$REMOTE_DIR/robot/start_robot_bridge.sh" \
    "$REMOTE_DIR/robot/start_state_bridge.sh"
if ! sudo -n true; then
    fail "passwordless sudo is required to install and restart systemd services (sudo -n failed)."
fi
sudo -n cp "$REMOTE_DIR/robot/teleop_realsense.service" /etc/systemd/system/teleop_realsense.service
sudo -n cp "$REMOTE_DIR/robot/teleop_robot_bridge.service" /etc/systemd/system/teleop_robot_bridge.service
sudo -n systemctl daemon-reload
sudo -n systemctl enable teleop_realsense.service teleop_robot_bridge.service
since=$(date '+%Y-%m-%d %H:%M:%S')
sudo -n systemctl restart teleop_realsense.service teleop_robot_bridge.service

deadline=$((SECONDS + 20))
ok=0
cam="unknown"
br="unknown"
logs=""
while (( SECONDS < deadline )); do
    cam=$(systemctl is-active teleop_realsense.service || true)
    br=$(systemctl is-active teleop_robot_bridge.service || true)
    logs=$(sudo -n journalctl -u teleop_realsense.service -u teleop_robot_bridge.service --since "$since" --no-pager || true)
    if [[ "$cam" == active && "$br" == active ]] \
        && grep -q "TCP control" <<<"$logs" \
        && grep -q "State port 5560" <<<"$logs"; then
        ok=1
        break
    fi
    if [[ "$cam" == failed || "$br" == failed ]]; then
        break
    fi
    sleep 1
done
echo "----- teleop_realsense.service / teleop_robot_bridge.service -----"
sudo -n journalctl -u teleop_realsense.service -u teleop_robot_bridge.service --since "$since" --no-pager || true
echo "teleop_realsense.service: $cam"
echo "teleop_robot_bridge.service: $br"
[[ "$ok" -eq 1 ]] || fail "services did not become ready. Check: journalctl -u teleop_realsense.service -u teleop_robot_bridge.service"
EOF
