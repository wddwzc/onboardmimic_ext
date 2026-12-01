"""Read pelvis height before a standing boot. Squat boot does not call this.

The controller runtime uses the project virtualenv, which does not provide
rclpy. The measurement therefore runs in the system interpreter after sourcing
the same ROS setup the bridge uses.
"""
import math
import os
from pathlib import Path
import subprocess


_READER = r'''
import math, os, time
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from unitree_go.msg import SportModeState
timeout = float(os.environ.get("BOOT_HEIGHT_TIMEOUT", "1.5"))
context = rclpy.context.Context()
rclpy.init(context=context)
height = None
try:
    node = rclpy.create_node("onboardmimic_boot_height", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    def save(message):
        global height
        value = float(message.position[2])
        if math.isfinite(value):
            height = value
    for topic in ("/lf/odommodestate", "/odommodestate"):
        node.create_subscription(SportModeState, topic, save, qos)
    deadline = time.monotonic() + timeout
    while height is None and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.05)
    executor.shutdown()
    node.destroy_node()
finally:
    context.shutdown()
print("none" if height is None else "%.6f" % height)
'''


def stand_block_reason(height):
    if not isinstance(height, (int, float)) or not math.isfinite(height):
        return '没有有限的骨盆高度'
    if height < 0.4:
        return '骨盆高度低于 0.4 m'
    return ''


def _go_setup(workspace):
    """SportModeState lives in unitree_go, which the hg workspace may not install."""
    install = Path(workspace).resolve().parent
    if (install/'unitree_go').is_dir():
        return ''
    roots = [install.parent, Path.home()/'ROS2', Path.home()]
    seen = set()
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in ('*/install/setup.bash', '*/*/install/setup.bash'):
            for path in root.glob(pattern):
                if path in seen:
                    continue
                seen.add(path)
                if (path.parent/'unitree_go').is_dir():
                    return str(path)
    return ''


def ros_environment():
    from onboardmimic.robots.unitree_g1.setup_support import read_env
    configured = {}
    path = Path.home()/'.config/onboardmimic/bridge.env'
    if path.is_file():
        configured = read_env(path)
    ros = os.environ.get('ROS_SETUP') or configured.get('ROS_SETUP') or '/opt/ros/foxy/setup.bash'
    workspace = os.environ.get('UNITREE_ROS_SETUP') or configured.get('UNITREE_ROS_SETUP') or ''
    domain = os.environ.get('CYCLONEDDS_URI') or configured.get('CYCLONEDDS_URI') or ''
    return ros, workspace, domain, _go_setup(workspace) if workspace else ''


def read_height(timeout=1.5):
    """Return SportModeState.position[2] from the first fresh odometry sample."""
    ros, workspace, domain, go_setup = ros_environment()
    if not workspace:
        raise RuntimeError('未配置 UNITREE_ROS_SETUP')
    env = dict(os.environ, BOOT_HEIGHT_TIMEOUT=str(timeout), RMW_IMPLEMENTATION='rmw_cyclonedds_cpp')
    if domain:
        env['CYCLONEDDS_URI'] = domain
    result = subprocess.run(
        ['bash', '--noprofile', '--norc', '-c',
         'source "$1" >/dev/null && source "$2" >/dev/null && '
         'if [ -n "$5" ]; then source "$5" >/dev/null || true; fi && '
         'if [ -n "$4" ]; then export CYCLONEDDS_URI="$4"; fi && '
         'export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp && '
         'exec /usr/bin/python3 -c "$3"',
         'boot-height', ros, workspace, _READER, domain, go_setup],
        capture_output=True, text=True, timeout=timeout + 3, env=env)
    if result.returncode:
        detail = (result.stderr or result.stdout or 'ROS 高度读取失败').strip()
        raise RuntimeError(detail.splitlines()[-1][:300])
    line = (result.stdout or '').strip().splitlines()[-1]
    if line == 'none':
        return None
    return float(line)


def read_stand_block(timeout=1.5):
    try:
        return stand_block_reason(read_height(timeout))
    except Exception as exc:
        return '没有有限的骨盆高度：' + str(exc)
