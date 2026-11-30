#!/usr/bin/env bash
# Copy compare/bridge/robot to the G1 and build .venv-robot there.
# Does not install ROS 2 and does not start the bridge.
set -eo pipefail

remote_user="${EGH_REMOTE_USER:-unitree}"
remote_host="${EGH_REMOTE_HOST:-192.168.0.233}"
remote_dir="${EGH_REMOTE_DIR:-/home/unitree/Projects/teleop_bridge}"
ros_setup="${EGH_ROS_SETUP:-/opt/ros/humble/setup.bash}"

case "${1:-}" in
    --help|-h)
        echo "Usage: bash compare/bridge/install_robot_bridge.sh [--check]"
        echo "Syncs compare/bridge/robot to ${remote_user}@${remote_host}:${remote_dir}/robot"
        echo "Then builds ${remote_dir}/.venv-robot. ROS 2 must already be installed."
        echo "Installs python3-venv on the robot when ensurepip is missing."
        echo "Override with EGH_REMOTE_USER, EGH_REMOTE_HOST, EGH_REMOTE_DIR, EGH_ROS_SETUP."
        exit 0 ;;
    ""|--check) ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
(( $# <= 1 )) || { echo "Expected at most one option." >&2; exit 2; }

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
robot_src="$script_dir/robot"
[[ -f "$robot_src/bridge.py" && -f "$robot_src/pyproject.toml" ]] || {
    echo "ERROR: robot package is missing under $robot_src" >&2
    exit 1
}
command -v rsync >/dev/null || { echo "ERROR: rsync is required on this machine" >&2; exit 1; }
command -v ssh >/dev/null || { echo "ERROR: ssh is required on this machine" >&2; exit 1; }

ssh_mux="$(mktemp -d)"
cleanup_ssh() {
    ssh -o "ControlPath=$ssh_mux/cm" -O exit "${remote_user}@${remote_host}" >/dev/null 2>&1 || true
    rm -rf "$ssh_mux"
}
trap cleanup_ssh EXIT
ssh_opts=(-o ControlMaster=auto -o ControlPersist=180 -o "ControlPath=$ssh_mux/cm")

echo "Syncing $robot_src/ -> ${remote_user}@${remote_host}:${remote_dir}/robot/"
ssh "${ssh_opts[@]}" "${remote_user}@${remote_host}" "mkdir -p '$remote_dir'"
rsync -a --delete \
    -e "ssh ${ssh_opts[*]}" \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude '.venv-robot/' \
    "$robot_src/" "${remote_user}@${remote_host}:${remote_dir}/robot/"

if [[ "${1:-}" != --check ]]; then
    echo "Ensuring python3-venv on ${remote_user}@${remote_host}"
    # The script is a remote argument, so sudo can read its password from the tty.
    venv_setup="$(cat <<'EOS'
set -eo pipefail
if python3 -c 'import ensurepip' >/dev/null 2>&1; then
    echo "python3-venv already present."
    exit 0
fi
echo "Installing python3-venv; system python3 has no ensurepip module."
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv
python3 -c 'import ensurepip'
EOS
)"
    ssh -t "${ssh_opts[@]}" "${remote_user}@${remote_host}" "bash -c $(printf '%q' "$venv_setup")"
fi

ssh "${ssh_opts[@]}" "${remote_user}@${remote_host}" \
    "ROS_SETUP='$ros_setup' REMOTE_DIR='$remote_dir' CHECK_ONLY='${1:-}' bash -s" <<'EOF'
set -eo pipefail
fail() { echo "ERROR: $*" >&2; exit 1; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] ||
    fail "The onboard installer requires ARM64 Linux."
[[ -f "$ROS_SETUP" ]] || fail "ROS 2 is not installed: missing $ROS_SETUP"
for tool in python3 git cmake make g++ colcon rsync; do
    command -v "$tool" >/dev/null || fail "Missing prerequisite: $tool"
done
python3 -c 'import ensurepip' >/dev/null 2>&1 ||
    fail "python3-venv / ensurepip is missing. On the robot: sudo apt-get install -y python3-venv"

case "$ROS_SETUP" in
    */foxy/*) expected_py="3.8" ;;
    */humble/*) expected_py="3.10" ;;
    *) expected_py="" ;;
esac
if [[ -n "$expected_py" ]]; then
    python3 -c 'import sys; raise SystemExit(0 if "%d.%d" % sys.version_info[:2] == sys.argv[1] else 1)' "$expected_py" ||
        fail "This ROS setup expects Python $expected_py."
fi
if [[ "$CHECK_ONLY" == --check ]]; then
    echo "Prerequisite checks passed; no installation or hardware access performed."
    exit 0
fi

project_root="$REMOTE_DIR"
venv="$project_root/.venv-robot"
if [[ ! -e "$venv" ]]; then
    python3 -m venv "$venv"
else
    [[ -x "$venv/bin/python" ]] || fail "Existing $venv is not a usable environment; left unchanged."
fi
python="$venv/bin/python"
if [[ -n "$expected_py" ]]; then
    "$python" -c 'import sys; raise SystemExit(0 if "%d.%d" % sys.version_info[:2] == sys.argv[1] else 1)' "$expected_py" ||
        fail "Existing environment must use Python $expected_py."
fi
"$python" -m pip install --upgrade pip setuptools wheel

checkout() {
    local repository="$1" revision="$2" destination="$3"
    if [[ ! -e "$destination" ]]; then
        git init "$destination"
        git -C "$destination" remote add origin "$repository"
        git -C "$destination" fetch --depth 1 origin "$revision"
        git -C "$destination" checkout --detach FETCH_HEAD
    fi
    [[ "$(git -C "$destination" rev-parse HEAD)" == "$revision" ]] ||
        fail "Revision mismatch in $destination; existing files were not replaced."
    git -C "$destination" diff --quiet HEAD -- ||
        fail "Modified upstream source in $destination; left unchanged."
}
sources="$venv/sources"
mkdir -p "$sources"
checkout https://github.com/eclipse-cyclonedds/cyclonedds.git 9995905bce6c4cf9f740d6438bbf7fcfd1c83dfd "$sources/cyclonedds"
checkout https://github.com/ros2/rmw_cyclonedds.git c12abc56983204f1d91f2d839d394528c7b29b42 "$sources/rmw_cyclonedds"
checkout https://github.com/unitreerobotics/unitree_ros2.git 668d1ec5a05d1c38d3306bdca7d59f2ba3581a88 "$sources/unitree_ros2"
checkout https://github.com/unitreerobotics/unitree_sdk2_python.git 814556d15970dd2ecf1c9984e845ca02ab07e206 "$sources/sdk"

workspace="$venv/ros_ws"
stage() { mkdir -p "$2"; cp -R "$1/." "$2/"; }
stage "$sources/cyclonedds" "$workspace/src/cyclonedds"
stage "$sources/rmw_cyclonedds" "$workspace/src/rmw_cyclonedds"
for package in unitree_api unitree_go unitree_hg; do
    stage "$sources/unitree_ros2/cyclonedds_ws/src/unitree/$package" "$workspace/src/$package"
done

cd "$workspace"
export CMAKE_BUILD_PARALLEL_LEVEL=2
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH
colcon build --executor sequential --packages-select cyclonedds --cmake-args -DBUILD_TESTING=OFF
set +u
source "$ROS_SETUP"
source "$workspace/install/setup.bash"
set -u
colcon build --executor sequential \
    --packages-select rmw_cyclonedds_cpp unitree_api unitree_go unitree_hg \
    --cmake-args -DBUILD_TESTING=OFF
set +u
source "$workspace/install/setup.bash"
set -u

export CYCLONEDDS_HOME="$workspace/install/cyclonedds"
"$python" -m pip install -e "$sources/sdk" "$project_root/robot[bridge,camera]"
"$python" -m pip check
"$venv/bin/eh2-robot-bridge" --check
echo "Installation complete. robot[bridge,camera] is installed (pyrealsense2, opencv)."
echo "No services or hardware were started."
echo "Source $ROS_SETUP, $workspace/install/setup.bash and $venv/bin/activate before use."
EOF
