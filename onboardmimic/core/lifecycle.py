"""Measured-feedback lifecycle shared by physical deployment and isolated tests.
Only launch/stop adapters own processes; this module never imports a robot SDK.
"""
import json
import logging
import math
import secrets
import time
from .gateway import Gateway, PlannerLease

MAINTENANCE_ACTIONS = (1, 2, 3, 4, 5, 6)
MAINTENANCE_BUSY = (1, 3, 4, 6, 8, 9)


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def maintenance_controls(active, phase, low_torque, ready):
    """Button enablement for the maintenance panel. Phase numbers match MaintenanceMode."""
    phase = _as_int(phase)
    low = _as_int(low_torque)
    busy = phase in MAINTENANCE_BUSY
    if phase == 5:
        low_action, low_label = 6, '站起'
    elif phase == 2 or low in (1, 2, 3):
        low_action, low_label = 2, '低扭站立'
    else:
        low_action, low_label = 1, '低扭站立'
    return dict(
        maintenance_low_enabled=bool(active) and not busy and ((phase == 0 and bool(ready)) or phase in (2, 5)),
        maintenance_low_action=low_action,
        maintenance_low_label=low_label,
        maintenance_squat_enabled=bool(active) and phase in (2, 7),
        maintenance_squat_action=5 if phase == 7 else 3,
        maintenance_relax_enabled=bool(active) and phase == 5,
        maintenance_relax_action=4)


class Lifecycle(Gateway):
    def __init__(self, baseline, launch, read_log, guard, physical=False, clock=time.monotonic, *, robot, backend, require_continuity=True):
        super().__init__(baseline, clock)
        self.robot, self.backend = robot, backend
        self.lease = PlannerLease(min(.5, backend.max_speed), max_speed=backend.max_speed)
        self.require_continuity = require_continuity
        self.launch, self.read_log, self.guard = launch, read_log, guard
        self.physical = physical
        self.latest = {}
        self.process = None
        self.failure = ''
        self.phase_deadline = 0.
        self.still_since = None
        self.start_pending = False
        self.pose_reader = None
        self.input_mode = 'planner'
        self.mode_pending = False
        self.mode_requested_at = 0.
        self.mode_error = ''
        self.policy_feedback = None
        self.infer_executing = False
        self.infer_frozen = False
        self.token_hz = 0.0
        self.infer_settled = False
        self.infer_execute_since = None
        self.maintenance_burst = None
        self.maintenance_seq = 0
        self.maintenance_hint = ''
        self.maintenance_hint_until = 0.

    def ingest(self, topic, value):
        with self.lock:
            self.robot.ingest(topic, value, self.clock())
            normalized = self.backend.decode_status(topic, value)
            if normalized is not None:
                self.policy_feedback = (self.clock(), normalized)
                self.token_hz = float(normalized.get('token_hz') or 0.0)
                self.infer_settled = bool(normalized.get('infer_settled'))
                hint = normalized.get('maintenance_reason') or normalized.get('low_torque_reason') or ''
                if hint:
                    self.maintenance_hint = str(hint)
                    self.maintenance_hint_until = self.clock() + 2.0
            if topic in self.robot.state_topics:
                self.latest[topic] = (self.clock(), value)

    def telemetry(self):
        return self.robot.telemetry(self.latest, self.baseline, self.clock())

    def feedback_ready(self):
        return not self.require_continuity or self.robot.feedback_ready(self.latest,self.clock())

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def halt(self, error=''):
        # Caller holds lock: a queued start cannot survive this generation change.
        self.epoch = secrets.token_hex(16)
        self.sequence.clear()
        self.lease.stop()
        self.input_mode = 'planner'
        self.stop_infer_execution()
        self.mode_pending = False
        self.last_packet = None
        self.start_pending = False
        self.still_since = None
        self.phase = 'error' if error else 'stopped'
        self.failure = error
        if self.alive():
            self.process.kill()
            try:
                self.process.wait(timeout=3)
            except Exception as exc:
                self.phase = 'error'
                self.failure = '控制进程退出未确认：' + str(exc)
                raise RuntimeError(self.failure) from exc

    def tick(self):
        with self.lock:
            now = self.clock()
            if self.phase in ('stopped', 'error'):
                return
            if not self.alive():
                self.halt('机载控制进程已退出')
                return
            t = self.telemetry()
            if not self.robot.safe(t):
                self.halt('真实状态/IMU失效、关节故障或超速，已终止控制进程')
                return
            text = self.read_log()
            progress = self.backend.progress(text)
            if (self.phase in ('loading', 'preparing', 'prepared')
                    and 'Init Done (maintenance pose)' in text):
                self.phase = 'active'
                self.start_pending = False
            elif self.phase in ('loading', 'preparing', 'prepared') and progress.armed:
                self.halt('检测到未请求的策略接管')
                return
            if self.phase in ('loading', 'preparing'):
                if progress.prepared:
                    self.phase = 'prepared'
                elif progress.preparing:
                    self.phase = 'preparing'
            elif self.phase == 'starting_policy' and progress.active:
                self.phase = 'active'
                self.start_pending = False
            if self.phase in ('loading', 'preparing', 'starting_policy') and now > self.phase_deadline:
                self.halt('回正或策略接管超时')
                return
            if self.phase != 'active':
                return
            self.tick_mode(now)
            if self.phase != 'active': return
            if self.input_mode in ('pose', 'infer') or self.mode_pending:
                self.last_packet = None
                self.still_since = None
                return
            mode, movement, facing, speed = self.lease.sample(now)
            still = (t['upright'] and t['max_speed_rad_s'] < .6 and
                     not self.lease.move and not self.lease.turn)
            self.still_since = (now if self.still_since is None else self.still_since) if still else None
            self.last_packet = dict(mode=mode, movement_direction=movement,
                                    facing_direction=facing, speed=speed)

    def status(self):
        with self.lock:
            self.tick()
            t = self.telemetry()
            value = dict(state=self.phase, mode='onboard_real' if self.physical else 'onboard_isolated',
                        robot=self.robot.label, robot_id=self.robot.id, backend=self.backend.id,
                        backend_label=self.backend.label, capabilities=sorted(self.backend.capabilities),
                        motion_enabled=self.physical, pids=[self.process.pid] if self.alive() else [],
                        pose_ready=self.phase == 'prepared' and self.robot.safe(t),
                        prepare_available=self.phase in ('stopped', 'error') and not self.alive() and self.robot.safe(t),
                        control_transferred=self.phase == 'active',
                        prepare_seconds=self.backend.prepare_seconds, reference_planner_handoff_seconds=self.backend.handoff_seconds,
                        workflow_error=self.failure,
                        stationary=self.stationary(t),
                        default_speed=self.lease.default_speed, max_speed=self.backend.max_speed,
                        control_owner=self.lease.owner,
                        control_exclusive=True,
                        input_mode=self.input_mode, mode_switch_pending=self.mode_pending,
                        mode_switch_error=self.mode_error,
                        pose_adapter_ready=self.pose_reader is not None,
                        pose_input_ready=bool(self.pose_reader and self.pose_reader.snapshot()['ready']),
                        pose_input_detail=self.pose_reader.snapshot().get('reason','') if self.pose_reader else 'Pose 适配器未加载',
                        input_mode_switch_available=self.phase == 'active' and not self.mode_pending,
                        planner_control_allowed=self.input_mode == 'planner' and not self.mode_pending,
                        token_hz=self.token_hz, infer_executing=self.input_mode == 'infer' and self.infer_executing,
                        infer_frozen=self.input_mode == 'infer' and self.infer_executing and self.infer_frozen,
                        infer_settled=self.infer_settled,
                        infer_enter_available=self.phase == 'active' and not self.mode_pending and self.input_mode == 'planner' and self.token_hz >= 20 and self.stationary(t) and not self.maintenance_blocks_mode(),
                        telemetry={k: v for k, v in t.items() if k not in ('q', 'dq')},
                        epoch=self.epoch, ticket=self.ticket(), ticket_ttl_ms=250,
                        lease_remaining_ms=max(0, round((self.lease.deadline-self.clock())*1000)))

            # Compatibility aliases for older HTTP clients.
            value['pico_pose_ready'] = value['pose_input_ready']
            value['pico_pose_detail'] = value['pose_input_detail']
            value.update(self.robot.feedback_status(self.latest,self.clock()))
            if not self.feedback_ready():
                for key in ('prepare_available','planner_control_allowed','input_mode_switch_available'):
                    value[key] = False
            value['planner_control_allowed'] &= 'planner' in self.backend.capabilities
            value['input_mode_switch_available'] &= 'pose' in self.backend.capabilities
            feedback = self.policy_feedback[1] if self.policy_feedback else {}
            phase = _as_int(feedback.get('maintenance_phase'))
            low = _as_int(feedback.get('low_torque'))
            ready = bool(feedback.get('low_torque_ready'))
            value.update(maintenance_controls(self.phase == 'active' and self.alive(), phase, low, ready))
            value['maintenance_phase'] = phase
            value['low_torque'] = low
            value['low_torque_ready'] = ready
            value['maintenance_reason'] = str(feedback.get('maintenance_reason') or '')
            value['low_torque_reason'] = str(feedback.get('low_torque_reason') or '')
            live = value['maintenance_reason'] or value['low_torque_reason']
            value['maintenance_hint'] = live or (self.maintenance_hint if self.clock() < self.maintenance_hint_until else '')
            value['boot_pose'] = self.backend.boot_pose() if hasattr(self.backend, 'boot_pose') else 'stand'
            value['boot_pose_editable'] = self.phase in ('stopped', 'error') and not self.alive()
            return value

    def maintenance_blocks_mode(self):
        if not self.policy_feedback:
            return False
        feedback = self.policy_feedback[1]
        return _as_int(feedback.get('maintenance_phase')) != 0 or _as_int(feedback.get('low_torque')) != 0

    def stationary(self, t):
        return bool(self.input_mode == 'planner' and not self.mode_pending and self.phase == 'active' and self.robot.safe(t) and t.get('upright') and
                    t['max_speed_rad_s'] < .6 and
                    not self.lease.move and not self.lease.turn and self.still_since is not None and
                    self.clock()-self.still_since >= .5)

    def request(self, route, x):
        # Record discrete requests only. Never log tokens, tickets or joint data.
        discrete=bool(x.get('action') or x.get('stop'))
        info={'route':route,'action':x.get('action'),
              'stop':bool(x.get('stop')),'client':x.get('client')}
        try:
            result=self._request(route,x)
        except (ValueError,RuntimeError) as exc:
            if discrete:logging.getLogger('control_audit').info(json.dumps(dict(info,result='rejected',reason=str(exc)),ensure_ascii=False))
            raise
        if discrete:logging.getLogger('control_audit').info(json.dumps(dict(info,result='accepted',state=result.get('state')),ensure_ascii=False))
        return result

    def _request(self, route, x):
        with self.lock:
            if route not in ('/api/controller', '/api/control'):
                raise ValueError('未知接口')
            if route == '/api/controller' and x.get('action') == 'estop':
                self.halt()
                return self.status()
            if not self.feedback_ready() and not (route == '/api/control' and x.get('stop') is True):
                self.validate(x)
                raise ValueError('主备状态反馈未就绪或正在切换，暂不接受新的运动指令')
            self.tick()
            self.validate(x)
            for flag in ('stop',):
                if flag in x and type(x[flag]) is not bool:
                    raise ValueError('布尔控制参数无效')
            now = self.clock()
            if route == '/api/controller':
                action = x.get('action')
                if action in ('select_pose', 'select_planner', 'select_infer'):
                    self.select_mode('pose' if action == 'select_pose' else 'infer' if action == 'select_infer' else 'planner', x)
                elif action == 'start_infer':
                    if self.maintenance_blocks_mode():
                        raise ValueError('低扭或蹲姿期间不能执行推理')
                    if self.phase != 'active' or self.input_mode != 'infer' or self.mode_pending or not self.alive():
                        raise ValueError('请先进入 Infer 并等待切换完成')
                    if self.token_hz < 20:
                        raise ValueError('Token 频率低于 20 Hz，不能开始执行')
                    if self.infer_executing and not self.infer_frozen:
                        raise ValueError('推理已在执行')
                    if not self.infer_executing and not self.infer_settled:
                        raise ValueError('Planner 站立尚未稳住')
                    self.infer_executing = True
                    self.infer_frozen = False
                    self.infer_execute_since = now
                elif action == 'pause_infer':
                    if self.input_mode != 'infer' or not self.infer_executing:
                        raise ValueError('推理未在执行，无法暂停')
                    self.infer_frozen = True
                elif action == 'reset_infer':
                    if self.input_mode != 'infer':
                        raise ValueError('当前不在 Infer')
                    self.stop_infer_execution()
                elif action == 'prepare_pose':
                    if self.phase not in ('stopped', 'error') or self.alive():
                        raise ValueError('请先急停再重新准备')
                    if not self.robot.safe(self.telemetry()):
                        raise ValueError('桥接反馈未就绪；未启动控制器')
                    # This guard must inspect live conflicts, not a cached preflight report.
                    self.guard()
                    # A slow guard must not turn stale feedback/tickets into permission.
                    self.validate_fresh(x)
                    if not self.robot.safe(self.telemetry()):
                        raise ValueError('检查期间反馈过期')
                    if self.physical and hasattr(self.backend, 'stand_boot_block'):
                        # The odometry read takes longer than the feedback freshness
                        # window. Release the lock so new samples can arrive, then
                        # admit the launch only with feedback newer than that read.
                        self.lock.release()
                        try:
                            reason = self.backend.stand_boot_block()
                        finally:
                            self.lock.acquire()
                        if reason:
                            raise ValueError(reason)
                        if self.phase not in ('stopped', 'error') or self.alive():
                            raise ValueError('请先急停再重新准备')
                        if not self.robot.safe(self.telemetry()):
                            raise ValueError('检查期间反馈过期')
                    self.lease = PlannerLease(self.lease.default_speed, max_speed=self.backend.max_speed)
                    self.failure = ''
                    self.mode_error = ''
                    self.still_since = None
                    self.phase = 'loading'
                    self.phase_deadline = self.clock()+self.backend.prepare_timeout
                    try:
                        self.process = self.launch()
                    except Exception as exc:
                        self.halt('启动失败：' + str(exc))
                        raise RuntimeError(self.failure) from exc
                elif action == 'start_policy':
                    if self.phase != 'prepared' or not self.robot.safe(self.telemetry()) or not self.alive():
                        raise ValueError('请先完成回正且保持有效反馈')
                    self.phase = 'starting_policy'
                    self.phase_deadline = now+self.backend.handoff_timeout
                    self.start_pending = True
                elif action == 'set_boot_pose':
                    if self.alive() or self.phase not in ('stopped', 'error'):
                        raise ValueError('控制器运行中不能更改启动姿态')
                    pose = x.get('boot_pose')
                    if not hasattr(self.backend, 'write_boot_pose'):
                        raise ValueError('当前控制器没有启动姿态')
                    self.backend.write_boot_pose(pose)
                elif action == 'maintenance':
                    if self.phase != 'active' or not self.alive():
                        raise ValueError('请先启动控制器')
                    try:
                        action_id = int(x.get('maintenance_action'))
                    except (TypeError, ValueError):
                        raise ValueError('未知维护动作')
                    if action_id not in MAINTENANCE_ACTIONS:
                        raise ValueError('未知维护动作')
                    self.maintenance_seq += 1
                    low = 1 if action_id == 1 else 0
                    self.maintenance_burst = (self.maintenance_seq, low, action_id, 5)
                else:
                    raise ValueError('未知操作')
            else:
                self.control_request(x, now)
            return self.status()

    def begin_mode(self,mode,reason=''):
        self.lease.stop();self.last_packet=None
        self.epoch=secrets.token_hex(16);self.sequence.clear()
        self.input_mode=mode;self.mode_pending=True;self.mode_requested_at=self.clock()
        self.mode_error=reason;self.still_since=None
        if mode != 'infer':
            self.stop_infer_execution()

    def stop_infer_execution(self):
        self.infer_executing = False
        self.infer_frozen = False
        self.infer_execute_since = None

    def select_mode(self,mode,x):
        if mode not in self.backend.capabilities:
            raise ValueError('控制器不支持此模式：'+mode)
        if mode in ('pose', 'infer') and self.maintenance_blocks_mode():
            raise ValueError('请先退出低扭或蹲姿，再切换模式')
        if self.phase!='active' or not self.alive() or not self.robot.safe(self.telemetry()):
            raise ValueError('请先启动控制器并保持反馈有效')
        if self.mode_pending:raise ValueError('模式正在切换，请等待控制器确认')
        if mode==self.input_mode:return
        if mode=='pose':
            if not self.stationary(self.telemetry()):raise ValueError('请先停止行走并等待站稳')
            if not self.pose_reader or not self.pose_reader.snapshot()['ready']:raise ValueError('人体追踪姿态尚未就绪')
            if not self.policy_feedback or self.clock()-self.policy_feedback[0]>.5:
                raise ValueError('控制器 模式反馈未就绪')
            if not self.pose_reader.snapshot()['ready']:raise ValueError('检查期间人体追踪数据已过期')
        if mode=='infer':
            if not self.stationary(self.telemetry()):raise ValueError('请先停止行走并等待站稳')
            if self.token_hz < 20:raise ValueError('Token 频率低于 20 Hz，不能进入 Infer')
            if not self.policy_feedback or self.clock()-self.policy_feedback[0]>.5:
                raise ValueError('控制器 模式反馈未就绪')
        self.begin_mode(mode)

    def tick_mode(self,now):
        if self.input_mode=='pose':
            ready=bool(self.pose_reader and self.pose_reader.snapshot()['ready'])
            if not ready:
                self.begin_mode('planner','人体追踪断流，已请求返回 Planner；需手动重新进入 Pose')
        if self.input_mode=='pose' and not self.mode_pending:
            if (not self.policy_feedback or now-self.policy_feedback[0]>.5 or
                self.policy_feedback[1].get('mode')!='pose' or self.policy_feedback[1].get('playing') is not True):
                self.begin_mode('planner','控制器 Pose 状态失效，返回 Planner')
        if self.input_mode=='infer' and not self.mode_pending:
            if (not self.policy_feedback or now-self.policy_feedback[0]>.5 or
                self.policy_feedback[1].get('mode')!='infer' or self.policy_feedback[1].get('playing') is not True):
                self.begin_mode('planner','控制器 Infer 状态失效，返回 Planner')
            elif self.infer_executing and not self.infer_frozen and self.token_hz < 20:
                self.stop_infer_execution()
                self.mode_error = 'Token 频率低于 20 Hz，已回到 Planner 站立'
            elif (self.infer_executing and self.infer_execute_since is not None and
                  now-self.infer_execute_since > .3 and
                  self.policy_feedback[1].get('infer_executing') is False):
                self.stop_infer_execution()
                self.mode_error = (self.policy_feedback[1].get('infer_stop_detail') or
                                   '推理未保持执行（控制器未给出原因）') + '，已回到 Planner 站立'
        if not self.mode_pending:return
        if self.policy_feedback:
            at,value=self.policy_feedback
            expected=value.get('mode')==self.input_mode
            if at>self.mode_requested_at+.1 and now-at<.25 and expected and value.get('playing') is True:
                self.mode_pending=False;return
        if now-self.mode_requested_at>2:
            if self.input_mode in ('pose', 'infer'):
                self.begin_mode('planner','模式接管未确认，返回 Planner')
            else:self.halt('Planner 回退超时，控制器未确认模式')

    def validate_fresh(self, x):
        # validate() already consumed the sequence; only recheck its signed timestamp.
        if self.clock()-float(x['ticket'].split(':')[0]) > .25:
            raise ValueError('冲突检查期间请求已过期，请重试')

    def control_request(self, x, now):
        if x.get('stop') is True:
            self.lease.accept(x, now)
            if self.phase == 'active' and self.input_mode == 'pose':
                self.begin_mode('planner', '已请求停止 Pose，返回 Planner 待命')
            elif self.phase == 'active' and self.input_mode == 'infer':
                self.begin_mode('planner', '已请求停止 Infer，返回 Planner 待命')
            return
        if 'planner' not in self.backend.capabilities:
            raise ValueError('控制器不支持 Planner')
        if self.input_mode != 'planner' or self.mode_pending:
            raise ValueError('Pose 接管或切换中，Planner 指令已拒绝')
        if self.phase != 'active' or not self.alive() or not self.robot.safe(self.telemetry()):
            raise ValueError('请先准备姿态并启动 控制器，且保持有效反馈')
        self.lease.accept(x, now)
