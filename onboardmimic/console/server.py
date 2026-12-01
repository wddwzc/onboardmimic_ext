"""Robot-local console. Boot and GET are read-only; setup requires an explicit POST."""
import argparse
import sys
import json
import math
import secrets
import subprocess
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from onboardmimic.core.client import OnboardClient
from onboardmimic.console.client import OnboardBackend

from onboardmimic.core.registry import catalog, select, select_input, DEFAULT_ROBOT, DEFAULT_BACKEND
from onboardmimic.core.paths import ROOT

CAMERA_RELAY_PID = Path('/tmp/onboardmimic-camera-relay.pid')
STATE_BRIDGE_PID = Path('/tmp/onboardmimic-state-bridge.pid')
BRIDGE_STATS = Path('/tmp/onboardmimic-state-bridge-stats.json')
CAMERA_STATS = Path('/tmp/onboardmimic-camera-relay-stats.json')
BRIDGE_CONFIG = ROOT / 'remote_bridge' / 'robot' / 'bridge_config.json'
DEFAULT_BRIDGE_CONFIG = {
    'bridge': {'enabled': True, 'state_port': 5560, 'cmd_port': 5561, 'udp_port': 5562, 'udp_target': ''},
    'camera': {'enabled': False, 'port': 5555, 'udp_port': 5556, 'target_ip': ''},
}


def camera_relay_state(pidfile=CAMERA_RELAY_PID):
    """Report the camera.py process recorded by start_camera.sh."""
    try:
        pid = int(pidfile.read_text().strip())
    except (OSError, ValueError):
        return {'camera_relay_running': False, 'camera_relay_type': ''}
    try:
        raw = Path('/proc/{}/cmdline'.format(pid)).read_bytes().replace(b'\0', b' ').decode()
    except OSError:
        return {'camera_relay_running': False, 'camera_relay_type': ''}
    if 'camera.py' not in raw:
        return {'camera_relay_running': False, 'camera_relay_type': ''}
    parts = raw.split()
    camera = ''
    if '--camera' in parts:
        index = parts.index('--camera') + 1
        if index < len(parts):
            camera = parts[index]
    elif parts and parts[-1] in ('realsense', 'stereo', 'stereo_left'):
        camera = parts[-1]
    return {'camera_relay_running': True, 'camera_relay_type': camera}


def _recorded_cmdline(pidfile):
    try:
        pid = int(Path(pidfile).read_text().strip())
        return Path('/proc/{}/cmdline'.format(pid)).read_bytes().replace(b'\0', b' ').decode()
    except (OSError, ValueError):
        return ''


def data_bridge_state(pidfile=STATE_BRIDGE_PID):
    """Report the bridge.py process recorded by start_bridge.sh."""
    running = 'bridge.py' in _recorded_cmdline(pidfile)
    # The button still reads camera_relay_running. While camera launch is paused,
    # that flag follows the state bridge.
    return {'camera_relay_running': running, 'camera_relay_type': ''}


def _image_rate(camera_running, camera_path):
    """UDP image frames have no ZMQ column. A stopped camera still keeps the row."""
    hz = None
    if camera_running:
        try:
            data = json.loads(Path(camera_path).read_text())
            if isinstance(data, dict) and isinstance(data.get('hz'), (int, float)) and not isinstance(data.get('hz'), bool):
                hz = data['hz']
        except (OSError, ValueError):
            hz = None
    return {'topic': '图像', 'zmq_hz': None, 'udp_hz': hz}


def bridge_rates(running, path=BRIDGE_STATS, camera_running=False, camera_path=CAMERA_STATS):
    """Read the bridge's one-second rate file and prepend the camera image rate."""
    send, receive = [], []
    if running:
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            data = {}
        if isinstance(data, dict):
            if isinstance(data.get('send'), list):
                send = list(data['send'])
            if isinstance(data.get('receive'), list):
                receive = list(data['receive'])
    return {'send': [_image_rate(camera_running, camera_path)] + send, 'receive': receive}


def soc_temperatures(root=Path('/sys/class/thermal')):
    """Read every thermal zone of this board; unreadable zones are skipped."""
    zones = []
    for zone in sorted(Path(root).glob('thermal_zone*'), key=lambda p: (len(p.name), p.name)):
        try:
            name = (zone / 'type').read_text().strip()
            celsius = int((zone / 'temp').read_text().strip()) / 1000
        except (OSError, ValueError):
            continue
        zones.append({'name': name or zone.name, 'celsius': round(celsius, 1)})
    return zones


def _ipv4(value, name):
    text = str(value if value is not None else '').strip()
    if not text:
        return ''
    parts = text.split('.')
    if len(parts) != 4 or any(not part.isdigit() or int(part) > 255 for part in parts):
        raise ValueError('{} 必须是 IPv4 或留空'.format(name))
    return text


def _port(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= int(value) <= 65535:
        raise ValueError('{} 必须是 1 到 65535 的端口'.format(name))
    return int(value)


def normalize_bridge_config(data):
    """Return a complete config, or raise ValueError for a bad field."""
    if not isinstance(data, dict):
        raise ValueError('配置必须是 JSON 对象')
    cleaned = {
        'bridge': dict(DEFAULT_BRIDGE_CONFIG['bridge']),
        'camera': dict(DEFAULT_BRIDGE_CONFIG['camera']),
    }
    for group, ports in (
        ('bridge', ('state_port', 'cmd_port', 'udp_port')),
        ('camera', ('port', 'udp_port')),
    ):
        incoming = data.get(group, {})
        if not isinstance(incoming, dict):
            raise ValueError('{} 配置必须是对象'.format(group))
        for name in ports:
            if name in incoming:
                cleaned[group][name] = _port(incoming[name], name)
        if 'enabled' in incoming:
            if not isinstance(incoming['enabled'], bool):
                raise ValueError('enabled 必须是布尔值')
            cleaned[group]['enabled'] = incoming['enabled']
    if 'udp_target' in data.get('bridge', {}):
        cleaned['bridge']['udp_target'] = _ipv4(data['bridge'].get('udp_target'), 'udp_target')
    if 'target_ip' in data.get('camera', {}):
        cleaned['camera']['target_ip'] = _ipv4(data['camera'].get('target_ip'), 'target_ip')
    return cleaned

class Console:
    def __init__(self, backend, static, runner=subprocess.run, connection=None, tracking=None,
                 robot_id=DEFAULT_ROBOT, backend_id=DEFAULT_BACKEND):
        robot, controller = select(robot_id, backend_id)
        self.selection = {'robot_id': robot.id, 'backend_id': controller.id}
        self.backend, self.static, self.runner = backend, Path(static), runner
        self.token = secrets.token_urlsafe(32)
        self.input_mode = "planner"
        self.mode_lock = threading.RLock()
        self.tracking = tracking or select_input("pico")
        self.connection = connection or robot.connection()
        self.bridge_config = BRIDGE_CONFIG

    def platform(self):
        """Describe installed adapters without connecting or changing control ownership."""
        return dict(catalog(), schema_version=1, selected=dict(self.selection),
                    switching={'supported': False, 'reason': 'service_configuration_required'})

    @property
    def connect_status(self):
        return self.connection.connect_status

    @connect_status.setter
    def connect_status(self, value):
        self.connection.connect_status = value

    def systemctl(self, *args):
        return self.runner(['systemctl','--user',*args], capture_output=True, text=True, timeout=4)

    def status(self):
        s = dict(self.backend.status())
        s = self.connection.status(s,self.runner)
        # Gateway is the sole mode authority.
        self.input_mode = s.get('input_mode', 'planner')
        s['input_mode'] = self.input_mode
        s.setdefault('pose_adapter_ready', False)
        s['input_mode_switch_available'] = bool(s.get('pose_adapter_ready') and s.get('input_mode_switch_available'))
        s['planner_control_allowed'] = bool(s.get('planner_control_allowed',True) and self.input_mode=='planner')
        if 'capabilities' in s:
            s['planner_control_allowed'] &= 'planner' in s['capabilities']
            s['input_mode_switch_available'] &= 'pose' in s['capabilities']
        s['tracking_input'] = {'id':self.tracking.id,'label':self.tracking.label,**self.tracking.status()}
        s['pico'] = s['tracking_input']  # Legacy console API alias.
        bridge_up = 'bridge.py' in _recorded_cmdline(STATE_BRIDGE_PID)
        camera = camera_relay_state()
        selected = self.load_bridge_config()
        required = []
        if selected['bridge']['enabled']:
            required.append(bridge_up)
        if selected['camera']['enabled']:
            required.append(camera['camera_relay_running'])
        s['camera_relay_running'] = bool(required) and all(required)
        s['camera_relay_type'] = camera['camera_relay_type']
        s['bridge_rates'] = bridge_rates(bridge_up, camera_running=camera['camera_relay_running'])
        s['soc_temperature'] = soc_temperatures()
        return s

    @property
    def pico_runs(self):
        return self.tracking.runs

    @pico_runs.setter
    def pico_runs(self, path):
        self.tracking.runs = Path(path)

    def pico_status(self):
        return self.tracking.status()

    def pico_skeleton(self):
        return self.tracking.skeleton()

    def command(self, x):
        # Serialize selection with all starts and control POSTs. Estop bypasses this lock.
        if x.get('action') == 'estop':
            return self._command(x)
        with self.mode_lock:
            if x.get('action') == 'select_input_mode':
                mode = x.get('input_mode')
                if mode not in ('planner', 'pose', 'infer'): raise ValueError('未知输入模式')
                status = self.status()
                if mode == 'infer':
                    if not status.get('infer_enter_available'):
                        raise ValueError('Token 频率不足或机器人尚未站稳')
                    self.backend.command('select_infer')
                    return self.status()
                if not status['input_mode_switch_available']:
                    raise ValueError('请先启动 控制器，并等待当前模式切换完成')
                self.backend.command('select_pose' if mode=='pose' else 'select_planner')
                return self.status()
            if x.get('action') in ('start_infer', 'pause_infer', 'reset_infer'):
                self.backend.command(x.get('action'))
                return self.status()
            if self.input_mode in ('pose', 'infer') and x.get('action') in ('prepare_pose', 'start_policy'):
                raise ValueError('请先返回 Planner 模式，再执行回正或启动')
            self._command(x)
            return self.status()

    def _command(self, x):
        action = x.get('action')
        if action in ('start_camera', 'stop_camera'):
            selected = self.load_bridge_config()
            bridge_on = selected['bridge']['enabled']
            camera_on = selected['camera']['enabled']
            if not bridge_on and not camera_on:
                raise ValueError('请先在配置里勾选要启动的数据桥')
            stopping = action == 'stop_camera'
            camera = x.get('camera')
            if camera_on and not stopping and camera not in ('realsense', 'stereo', 'stereo_left'):
                raise ValueError('相机类型必须是 realsense、stereo 或 stereo_left')
            if bridge_on:
                result = self._run_relay('start_bridge.sh', 'stop' if stopping else 'start')
                if result.returncode:
                    detail = (result.stderr or result.stdout or '状态桥启动失败').strip()
                    raise RuntimeError(detail)
            if camera_on:
                result = self._run_relay('start_camera.sh', 'stop' if stopping else camera)
                if result.returncode:
                    detail = (result.stderr or result.stdout or '相机启动失败').strip()
                    raise RuntimeError(detail)
            return self.status()
        if action == 'connect_services':
            s = self.status()
            if not s['setup_available']: raise ValueError('请先停止 控制器，或等待连接完成')
            # Explicit operator request may release vendor mode; never prepares or starts 控制器.
            result = self.connection.connect(self.runner)
            if result.returncode: raise RuntimeError(result.stderr.strip())
            return self.status()
        if action == 'disconnect_services':
            if not self.status().get('disconnect_available'): raise ValueError('请先急停控制器，且桥接正在运行')
            result = self.connection.disconnect(self.runner)
            if result.returncode: raise RuntimeError('断开服务失败：'+result.stderr.strip())
            return self.status()
        if action == 'estop':
            # Stop SONIC before the bridge, and stop the bridge (plus any pending
            # setup) even when the runtime is unreachable: a latched bridge keeps
            # publishing damping on /lowcmd and fights the next controller.
            error = None
            try:
                self.backend.command(action)
            except Exception as exc:
                error = exc
            result = self.connection.disconnect(self.runner)
            if result.returncode: raise RuntimeError('无法停止桥接：'+result.stderr.strip())
            if error: raise error
            return self.status()
        if action == 'set_boot_pose':
            pose = x.get('boot_pose')
            if pose not in ('stand', 'squat'):
                raise ValueError('起始姿态只能是站姿或蹲姿')
            self.backend.command(action, {'boot_pose': pose})
            return self.status()
        if action == 'maintenance':
            self.backend.command(action, {
                'maintenance_action': x.get('maintenance_action'),
                'low_torque': x.get('low_torque', 0)})
            return self.status()
        if action in ('prepare_pose','start_policy'):
            if not self.status()['setup_ready']: raise ValueError('请先连接控制服务')
            if action == 'prepare_pose':
                return self.backend.command(action, timeout=8)
        else: raise ValueError('未知操作')
        return self.backend.command(action)

    def _run_relay(self, script, argument):
        path = ROOT / 'remote_bridge' / 'robot' / script
        return self.runner(['bash', str(path), argument], capture_output=True, text=True, timeout=15)

    def control(self, x):
        with self.mode_lock:
            if self.input_mode == 'pose' and not x.get('stop'):
                raise ValueError('当前选择 Pose，网页的 Planner 指令已禁用')
            if self.input_mode == 'infer' and not x.get('stop'):
                raise ValueError('当前选择 Infer，网页的 Planner 指令已禁用')
            return self._control(x)

    def _control(self, x):
        if set(x)-{'client','seq','move','turn','speed','stop'}:
            raise ValueError('不支持的 Planner 参数')
        return self.backend.control(x)

    def load_bridge_config(self):
        try:
            data = json.loads(self.bridge_config.read_text())
        except (OSError, ValueError):
            data = {}
        try:
            return normalize_bridge_config(data)
        except ValueError:
            return normalize_bridge_config(DEFAULT_BRIDGE_CONFIG)

    def save_bridge_config(self, data):
        cleaned = normalize_bridge_config(data)
        self.bridge_config.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.bridge_config.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(self.bridge_config)
        return cleaned


def make_server(console, host='127.0.0.1', port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def reply(self, data, code=200, kind='application/json; charset=utf-8'):
            if not isinstance(data,bytes): data=json.dumps(data,ensure_ascii=False).encode()
            self.send_response(code); self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff'); self.end_headers();self.wfile.write(data)
        def do_GET(self):
            route=urlsplit(self.path).path
            try:
                if route=='/api/session':return self.reply({'token':console.token})
                if route=='/api/platform':return self.reply(console.platform())
                if route == '/api/controller':return self.reply(console.status())
                if route == '/api/bridge-config':return self.reply(console.load_bridge_config())
                if route in ('/api/pico/skeleton','/api/input/skeleton'):return self.reply(console.pico_skeleton())
                if route in ('/input-preview.js','/pico-skeleton.js'):
                    preview=console.tracking.preview_script()
                    return self.reply(preview.read_bytes() if preview else b'',kind='text/javascript; charset=utf-8')
                paths={'/':'index.html','/real':'index.html','/config':'config.html','/remote':'mobile.html','/real/remote':'mobile.html','/mobile.css':'mobile.css',
                       '/i18n.js':'i18n.js','/app.js':'app.js','/platform.js':'platform.js','/style.css':'style.css'}
                if route not in paths:return self.reply({'error':'Not found'},404)
                path=console.static/paths[route];data=path.read_text()
                kind={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8'}[path.suffix]
                self.reply(data.encode(),kind=kind)
            except Exception as exc:self.reply({'error':str(exc)},503)
        def do_POST(self):
            try:
                route=urlsplit(self.path).path
                if route not in ('/api/controller','/api/control','/api/bridge-config'):return self.reply({'error':'Not found'},404)
                origin=self.headers.get('Origin')
                if origin and urlsplit(origin).netloc!=self.headers.get('Host'):return self.reply({'error':'跨站控制已拒绝'},403)
                if not secrets.compare_digest(self.headers.get('X-Control-Token',''),console.token):return self.reply({'error':'请刷新控制页'},403)
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=2048:raise ValueError('无效请求长度')
                x=json.loads(self.rfile.read(size))
                if not isinstance(x,dict):raise ValueError('无效请求')
                if route == '/api/bridge-config':
                    return self.reply(console.save_bridge_config(x))
                self.reply(console.command(x) if route=='/api/controller' else console.control(x))
            except ValueError as exc:self.reply({'error':str(exc)},400)
            except Exception as exc:self.reply({'error':str(exc)},503)
    return ThreadingHTTPServer((host,port),Handler)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8769)
    p.add_argument('--pico-runs',type=Path);p.add_argument('--token-file',type=Path,required=True)
    p.add_argument('--input',default='pico');p.add_argument('--robot',default=DEFAULT_ROBOT);p.add_argument('--backend',default=DEFAULT_BACKEND)
    a=p.parse_args()
    robot, controller = select(a.robot,a.backend)
    if a.token_file.stat().st_mode & 0o077: p.error('Token file must be private')
    token=a.token_file.read_text().strip()
    if len(token)<32:p.error('Invalid token')
    backend=OnboardBackend(OnboardClient('http://127.0.0.1:18921',token,timeout=2),robot.id,controller.id)
    console=Console(backend,Path(__file__).parent/'static',connection=robot.connection(),tracking=select_input(a.input),
                    robot_id=robot.id,backend_id=controller.id)
    if a.pico_runs: console.pico_runs=a.pico_runs
    make_server(console,a.host,a.port).serve_forever()
