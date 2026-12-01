"""SONIC controller integration; no hardware I/O during discovery."""
import json
import os
from pathlib import Path
from onboardmimic.core.contracts import S0Backend, LaunchSpec, BackendProgress

DEPLOY = Path(__file__).resolve().parent/'deploy'
RESOURCES = DEPLOY/'onboard'
POLICY_VARIANTS = ('release', 'low_latency')
# The workstation's infer tokens must come from the same encoder as this decoder.
POLICY_VARIANT = os.environ.get('ONBOARDMIMIC_SONIC_POLICY', 'low_latency')
# Hardware motor order used by the controller's q_target array.
JOINT_NAMES = (
    '左髋俯仰', '左髋滚转', '左髋偏航', '左膝', '左踝俯仰', '左踝滚转',
    '右髋俯仰', '右髋滚转', '右髋偏航', '右膝', '右踝俯仰', '右踝滚转',
    '腰偏航', '腰滚转', '腰俯仰',
    '左肩俯仰', '左肩滚转', '左肩偏航', '左肘', '左腕滚转', '左腕俯仰', '左腕偏航',
    '右肩俯仰', '右肩滚转', '右肩偏航', '右肘', '右腕滚转', '右腕俯仰', '右腕偏航')
CONTINUITY_LIMIT_RAD = 1.5


def _status_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _status_text(value):
    return value if isinstance(value, str) else ''


BOOT_CONFIG = DEPLOY/'configs'/'maintenance_boot.yaml'


def parse_boot_pose(text):
    for raw in str(text).splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line.startswith('boot_pose:'):
            continue
        value = line.split(':', 1)[1].strip()
        if value in ('stand', 'squat'):
            return value
        raise ValueError('起始姿态只能是 stand 或 squat')
    return 'stand'


def infer_stop_detail(value):
    reason = value.get('infer_stop_reason') or ''
    if reason == 'token_rate':
        return '控制器收到的 Token 频率低于 20 Hz'
    if reason == 'token_unavailable':
        return '控制器取不到可用 Token（频率不足、尚未收到或维度不是 64）'
    if reason != 'continuity':
        return ''
    try:
        motor = int(value.get('infer_reject_motor'))
        delta = float(value.get('infer_reject_delta'))
        held = float(value.get('infer_reject_held'))
        target = float(value.get('infer_reject_target'))
    except (TypeError, ValueError):
        return '解码器第一条指令超出连续性限制'
    name = JOINT_NAMES[motor] if 0 <= motor < len(JOINT_NAMES) else '未知关节'
    if delta != delta:
        return f'解码器第一条指令含非有限值：{name}（电机 {motor}）'
    return (f'解码器第一条指令超出连续性限制：{name}（电机 {motor}）'
            f'当前 {held:+.2f} rad，目标 {target:+.2f} rad，偏差 {delta:.2f} rad'
            f'（上限 {CONTINUITY_LIMIT_RAD} rad）')


def controller_args(root, interface, robot=None):
    from onboardmimic.core.paths import ROOT
    if POLICY_VARIANT not in POLICY_VARIANTS:
        raise ValueError('Unknown SONIC policy variant: ' + POLICY_VARIANT)
    policy = 'policy/' + POLICY_VARIANT
    # root is the backend resource directory, retained for diagnostic callers.
    deploy = Path(root).parent
    return [str(deploy/'target/release/g1_deploy_onnx_ref'), interface,
        policy + '/model_decoder.onnx', 'reference/example/',
        '--obs-config', policy + '/observation_config.yaml',
        '--encoder-file', policy + '/model_encoder.onnx',
        '--planner-file','planner/target_vel/V2/planner_orin_compatible.onnx',
        '--input-type','zmq_manager','--output-type','zmq','--hand-type','none',
        '--zmq-host','127.0.0.1','--zmq-port','16686','--zmq-out-port','16687',
        '--zmq-robot-ip','127.0.0.1','--zmq-robot-state-port',str(robot.state_port if robot else 16660),
        '--zmq-robot-cmd-port',str(robot.command_port if robot else 16661),
        '--zmq-robot-lowcmd-udp-port',str(robot.command_udp_port if robot else 16663)]


class SonicBackend(S0Backend):
    id = 'sonic'
    label = 'SONIC'
    compatible_robots = frozenset(('unitree_g1',))
    capabilities = frozenset(('planner','pose','infer'))
    supported_inputs = frozenset(('pico',))

    def installer(self, robot):
        if robot.id not in self.compatible_robots:
            return super().installer(robot)
        from .setup import main
        return main

    def baseline(self, robot):
        return json.loads((RESOURCES/'baseline_q.json').read_text())

    def launch_spec(self, robot):
        interface, hardware_env = robot.controller_environment()
        env = dict(os.environ, SONIC_SIM_GESTURES='0', HAND_TYPE='none', **hardware_env)
        env.pop('SONIC_LOWCMD_ZMQ_FALLBACK',None)
        return LaunchSpec(controller_args(RESOURCES,interface,robot),DEPLOY,env)

    def progress(self, text):
        return BackendProgress(preparing='[LowCmd TX] transport=' in text,
            prepared='Init Done' in text, active='Bumpless policy handoff complete' in text,
            armed='CONTROL armed' in text)

    def decode_status(self, topic, value):
        if topic != 'g1_debug' or not isinstance(value,dict):
            return None
        encoder = value.get('encoder_mode')
        infer = value.get('infer_mode') is True
        try:
            token_hz = float(value.get('token_hz') or 0.0)
        except (TypeError, ValueError):
            token_hz = 0.0
        if infer:
            mode = 'infer'
        elif encoder == 2:
            mode = 'pose'
        elif encoder in (0, 1):
            mode = 'planner'
        else:
            mode = None
        return dict(mode=mode, playing=True if infer else value.get('play') is True,
                    token_hz=token_hz, infer_executing=value.get('infer_executing') is True,
                    infer_settled=value.get('infer_settled') is True,
                    infer_stop_detail=infer_stop_detail(value),
                    low_torque=_status_int(value.get('low_torque')),
                    low_torque_ready=bool(value.get('low_torque_ready')),
                    low_torque_reason=_status_text(value.get('low_torque_reason')),
                    maintenance_phase=_status_int(value.get('maintenance_phase')),
                    maintenance_reason=_status_text(value.get('maintenance_reason')))

    def boot_pose(self):
        try:
            return parse_boot_pose(BOOT_CONFIG.read_text())
        except (OSError, ValueError):
            return 'stand'

    def write_boot_pose(self, pose):
        if pose not in ('stand', 'squat'):
            raise ValueError('起始姿态只能是 stand 或 squat')
        BOOT_CONFIG.parent.mkdir(parents=True, exist_ok=True)
        temporary = BOOT_CONFIG.with_suffix('.yaml.tmp')
        temporary.write_text('boot_pose: %s\n' % pose)
        temporary.replace(BOOT_CONFIG)
        return pose

    def stand_boot_block(self):
        if self.boot_pose() == 'squat':
            return ''
        from onboardmimic.robots.unitree_g1.boot_height import read_stand_block
        return read_stand_block()

    def transport(self, gateway, robot):
        from .transport import Transport
        return Transport(gateway,state_port=robot.state_port)

    def pose_reader(self, input_id, path):
        if input_id != 'pico':
            return super().pose_reader(input_id,path)
        from .pico.pose_reader import PoseReader
        return PoseReader(path)
