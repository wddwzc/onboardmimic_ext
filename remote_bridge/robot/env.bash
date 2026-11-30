#!/usr/bin/env bash
# Local environment for the onboard robot bridge.
# Source this file. It does not modify ~/.bashrc or other login scripts.
#
#   source /home/unitree/Projects/OnboardMimic/remote_bridge/robot/env.bash
#
# Reuses the already installed ROS 2 Foxy, ~/cyclonedds_ws (CycloneDDS 0.10.2
# and rmw_cyclonedds_cpp), unitree_sdk2_python, and the Unitree message
# packages in ~/ROS2/unitree_ros2/cyclonedds_ws. Python packages live in
# .venv-robot in the parent remote_bridge directory.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Source this file: source ${BASH_SOURCE[0]}" >&2
    exit 1
fi

_hb_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_hb_venv="${_hb_root}/../.venv-robot"
_hb_ros="/opt/ros/foxy/setup.bash"
_hb_cyc_setup="/home/unitree/cyclonedds_ws/install/setup.bash"
_hb_cyc_home="/home/unitree/cyclonedds_ws/install/cyclonedds"
_hb_msgs="/home/unitree/ROS2/unitree_ros2/cyclonedds_ws/install"

_hb_nounset=0
case $- in
    *u*) _hb_nounset=1 ;;
esac

_hb_fail() {
    echo "env.bash: $*" >&2
    [[ "${_hb_nounset}" -eq 1 ]] && set -u
    return 1
}

[[ -f "${_hb_ros}" ]] || _hb_fail "ROS 2 Foxy setup is missing: ${_hb_ros}" || return 1
[[ -f "${_hb_cyc_setup}" ]] || _hb_fail "cyclonedds_ws setup is missing: ${_hb_cyc_setup}" || return 1
[[ -d "${_hb_cyc_home}" ]] || _hb_fail "CycloneDDS install is missing: ${_hb_cyc_home}" || return 1
[[ -x "${_hb_venv}/bin/python" ]] || _hb_fail "project venv is missing: ${_hb_venv}" || return 1

# ROS and colcon setup scripts read variables that may be unset.
set +u

_hb_prepend() {
    local var="$1"
    local value="$2"
    local current="${!var-}"
    local part filtered=""
    local IFS=':'
    for part in ${current}; do
        [[ -z "${part}" || "${part}" == "${value}" ]] && continue
        filtered="${filtered:+${filtered}:}${part}"
    done
    export "${var}=${value}${filtered:+:${filtered}}"
}

source "${_hb_ros}"
source "${_hb_cyc_setup}"

for _pkg in unitree_api unitree_go unitree_hg; do
    _prefix="${_hb_msgs}/${_pkg}"
    [[ -d "${_prefix}/lib/python3.8/site-packages" ]] || _hb_fail "Unitree message package is missing: ${_prefix}" || return 1
    _hb_prepend AMENT_PREFIX_PATH "${_prefix}"
    _hb_prepend CMAKE_PREFIX_PATH "${_prefix}"
    _hb_prepend LD_LIBRARY_PATH "${_prefix}/lib"
    _hb_prepend PYTHONPATH "${_prefix}/lib/python3.8/site-packages"
done

# Keep libddsc 0.10.2 ahead of /usr/local/lib.
_hb_prepend LD_LIBRARY_PATH "${_hb_cyc_home}/lib"

source "${_hb_venv}/bin/activate"

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_HOME="${_hb_cyc_home}"
# ~/cyclonedds_ws/cyclonedds.xml already selects eth0. Set it only when the
# caller has not chosen another CycloneDDS config.
if [[ -z "${CYCLONEDDS_URI:-}" ]]; then
    export CYCLONEDDS_URI="/home/unitree/cyclonedds_ws/cyclonedds.xml"
fi

[[ "${_hb_nounset}" -eq 1 ]] && set -u
unset -f _hb_prepend _hb_fail
unset _hb_root _hb_venv _hb_ros _hb_cyc_setup _hb_cyc_home _hb_msgs _hb_nounset _pkg _prefix
