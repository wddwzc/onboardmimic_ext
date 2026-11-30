"""Wuji Hand 2 driver used by the robot bridge.

Connects the hands listed in wuji_hand2_config.json, reads joint_states, and
sends MIT joint commands at 120 Hz. The bridge owns UDP and ZMQ transport.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time

TOTAL_JOINTS = 20
EFFORT_LIMIT_A = {"left": 1.5, "right": 1.0}
MIT_KP = 5.0
MIT_KD = 0.1
CONTROL_HZ = 120
RAMP_SEC = 1.0
ENABLED_EXT_STATE = 2
ENABLE_TIMEOUT_SEC = 5.0
STATE_TIMEOUT_SEC = 3.0

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "wuji_hand2_config.json"
)


class _Stopped(Exception):
    pass


def _numbers(values, count):
    """Return ``count`` finite floats, or None when the sequence is unusable."""
    if isinstance(values, (str, bytes)):
        return None
    try:
        items = list(values)
    except TypeError:
        return None
    if len(items) != count:
        return None
    numbers = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        number = float(item)
        if not math.isfinite(number):
            return None
        numbers.append(number)
    return numbers


def parse_joint_command(position, effort=None):
    """Return ``(position, effort_or_None)`` for one hand, or None to reject it.

    ``effort`` is omitted as None. A present effort must be 20 finite floats.
    """
    positions = _numbers(position, TOTAL_JOINTS)
    if positions is None:
        return None
    if effort is None:
        return positions, None
    efforts = _numbers(effort, TOTAL_JOINTS)
    if efforts is None:
        return None
    return positions, efforts


def _address(ip, port):
    text = str(ip).strip()
    if ":" in text:
        return text
    return "{}:{}".format(text, int(port))


def load_hand_specs(path):
    """Return ``(side, serial, address)`` for each hand selected by the config."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("wuji config must be an object")
    port = data.get("udp_port", 50001)
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("invalid udp_port")
    side = str(data.get("side", "both")).strip().lower()
    if side == "both":
        names = ("left", "right")
    elif side in ("left", "right"):
        names = (side,)
    else:
        raise ValueError("invalid side")
    specs = []
    for name in names:
        item = data.get(name)
        if not isinstance(item, dict):
            raise ValueError("missing {}".format(name))
        serial = str(item.get("hand_sn", "")).strip()
        ip = str(item.get("hand_ip", "")).strip()
        if not serial or not ip:
            raise ValueError("missing hand_sn or hand_ip for {}".format(name))
        specs.append((name, serial, _address(ip, port)))
    return specs


def _is_side(reported, side):
    text = str(reported).strip().lower()
    value = str(getattr(reported, "value", "")).strip().lower()
    name = str(getattr(reported, "name", "")).strip().lower()
    return side in (text, value, name) or text.endswith("." + side)


def _finite_or_keep(previous, value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return previous
    if not math.isfinite(number):
        return previous
    return number


class _JointCache:
    def __init__(self):
        self.position = [0.0] * TOTAL_JOINTS
        self.velocity = [0.0] * TOTAL_JOINTS
        self.effort = [0.0] * TOTAL_JOINTS
        self.timestamp_us = 0


def _update_cache(cache, frame, nid_to_index):
    """Scatter one joint_states frame. Joints missing from it keep their last value."""
    header = getattr(frame, "header", None)
    if header is not None:
        stamp = getattr(header, "timestamp_us", None)
        try:
            if stamp is not None:
                cache.timestamp_us = int(stamp)
        except (TypeError, ValueError):
            pass
    written = 0
    for entry in frame.joints:
        try:
            index = int(nid_to_index(entry.nid))
        except Exception:
            continue
        if index < 0 or index >= TOTAL_JOINTS:
            continue
        cache.position[index] = _finite_or_keep(cache.position[index], entry.position)
        cache.velocity[index] = _finite_or_keep(cache.velocity[index], entry.velocity)
        cache.effort[index] = _finite_or_keep(cache.effort[index], entry.effort)
        written += 1
    return written


def _drain_latest(subscription):
    """Return the newest queued frame. ``recv`` yields the oldest, then None."""
    latest = None
    while True:
        frame = subscription.recv()
        if frame is None:
            return latest
        latest = frame


class _CommandState:
    """Hold the enable pose, ramp the first target for one second, then track."""

    def __init__(self):
        self.hold = [0.0] * TOTAL_JOINTS
        self.start = [0.0] * TOTAL_JOINTS
        self.cmd_position = [0.0] * TOTAL_JOINTS
        self.cmd_effort = [0.0] * TOTAL_JOINTS
        self.ramp_step = 0

    def set_hold(self, pose):
        self.hold = list(pose)
        self.start = list(pose)
        self.cmd_position = list(pose)
        self.cmd_effort = [0.0] * TOTAL_JOINTS
        self.ramp_step = 0

    def step(self, target, ramp_steps):
        """Advance one tick. ``target`` is None or ``(position, effort_or_None)``."""
        if target is None:
            self.cmd_position = list(self.hold)
            self.cmd_effort = [0.0] * TOTAL_JOINTS
            return list(self.cmd_position), list(self.cmd_effort)
        goal_position, goal_effort = target
        if goal_effort is None:
            goal_effort = [0.0] * TOTAL_JOINTS
        if self.ramp_step == 0:
            self.start = list(self.cmd_position)
        if self.ramp_step < ramp_steps:
            self.ramp_step += 1
            alpha = self.ramp_step / float(ramp_steps)
            self.cmd_position = [
                start + alpha * (goal - start)
                for start, goal in zip(self.start, goal_position)
            ]
            self.cmd_effort = [alpha * value for value in goal_effort]
        else:
            self.cmd_position = list(goal_position)
            self.cmd_effort = list(goal_effort)
        return list(self.cmd_position), list(self.cmd_effort)


class _Hand:
    def __init__(self, side, serial, device):
        self.side = side
        self.serial = serial
        self.device = device
        self.enabled = False
        self.state_sub = None
        self.publisher = None
        self.cache = _JointCache()
        self.command = _CommandState()
        self.goal = None
        self.last_error = 0.0


class WujiDriver:
    """Own the hand connections and the 120 Hz command loop."""

    def __init__(self, config_path=""):
        self._config_path = config_path or DEFAULT_CONFIG_PATH
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._closed = False
        self._targets = {}
        self._snapshots = {}

    def start(self):
        """Start the connection thread. SDK import happens on that thread."""
        os.environ.setdefault("WUJI_TELEMETRY_DISABLE", "1")
        with self._lock:
            if self._closed:
                return False
            if self._thread is not None:
                return True
            self._stop.clear()
            thread = threading.Thread(target=self._run, name="wuji-hand", daemon=True)
            self._thread = thread
            # Start before releasing the lock so close() cannot join early.
            thread.start()
        return True

    def latest(self, side):
        """Return ``(position, velocity, effort, timestamp_us)`` or None."""
        with self._lock:
            if self._closed:
                return None
            snapshot = self._snapshots.get(side)
            if snapshot is None:
                return None
            return (
                list(snapshot[0]),
                list(snapshot[1]),
                list(snapshot[2]),
                snapshot[3],
            )

    def set_command(self, side, position, effort=None):
        """Store the latest target for one side. The control thread applies it."""
        parsed = parse_joint_command(position, effort)
        if parsed is None or side not in ("left", "right"):
            return False
        with self._lock:
            if self._closed:
                return False
            self._targets[side] = parsed
        return True

    def close(self):
        """Ask the control thread to disable the hands, then wait for it."""
        with self._lock:
            thread = self._thread
            self._closed = True
        self._stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=8.0)
            if thread.is_alive():
                print("[Wuji] shutdown timed out", file=sys.stderr, flush=True)
                return
        with self._lock:
            if self._thread is thread:
                self._thread = None

    def _log(self, text):
        print("[Wuji] {}".format(text), flush=True)

    def _log_error(self, text):
        print("[Wuji] {}".format(text), file=sys.stderr, flush=True)

    def _check_stop(self):
        if self._stop.is_set():
            raise _Stopped()

    def _copy_target(self, side):
        with self._lock:
            item = self._targets.get(side)
            if item is None:
                return None
            position = list(item[0])
            effort = None if item[1] is None else list(item[1])
            return position, effort

    def _publish_snapshot(self, hand):
        snapshot = (
            list(hand.cache.position),
            list(hand.cache.velocity),
            list(hand.cache.effort),
            int(hand.cache.timestamp_us),
        )
        with self._lock:
            if self._closed:
                return
            self._snapshots[hand.side] = snapshot

    def _release_hand(self, hand):
        if hand.enabled and hand.device is not None:
            try:
                hand.device.disable()
                hand.enabled = False
                self._log("{}: disabled".format(hand.side))
            except Exception as exc:
                self._log_error("{}: disable failed: {}".format(hand.side, exc))
        for handle in (hand.publisher, hand.state_sub):
            if handle is None:
                continue
            try:
                handle.close()
            except Exception:
                pass
        hand.publisher = None
        hand.state_sub = None

    def _wait_enabled(self, device, diag_sub, nid_to_index):
        deadline = time.monotonic() + ENABLE_TIMEOUT_SEC
        while time.monotonic() < deadline:
            self._check_stop()
            frame = _drain_latest(diag_sub)
            if frame is not None:
                ready = [False] * TOTAL_JOINTS
                for entry in frame.joints:
                    try:
                        index = int(nid_to_index(entry.nid))
                    except Exception:
                        continue
                    if index < 0 or index >= TOTAL_JOINTS:
                        continue
                    if entry.status_word.ext_state == ENABLED_EXT_STATE:
                        ready[index] = True
                if all(ready):
                    return
            if self._stop.wait(0.05):
                raise _Stopped()
        raise RuntimeError(
            "{}: enable timeout".format(getattr(device, "serial_number", "hand"))
        )

    def _read_start_pose(self, state_sub, cache, nid_to_index):
        deadline = time.monotonic() + STATE_TIMEOUT_SEC
        while time.monotonic() < deadline:
            self._check_stop()
            frame = _drain_latest(state_sub)
            if frame is not None and _update_cache(cache, frame, nid_to_index) == TOTAL_JOINTS:
                return
            if self._stop.wait(0.002):
                raise _Stopped()
        raise RuntimeError(
            "no complete joint_states frame within {:.0f} s".format(STATE_TIMEOUT_SEC)
        )

    def _connect_one(self, manager, spec, sdk):
        side, serial, address = spec
        self._check_stop()
        self._log("{}: connecting {}".format(side, address))
        try:
            device = manager.connect(address=address, device_name="{}_hand".format(side))
        except _Stopped:
            raise
        except Exception as exc:
            self._log_error("{}: connect failed: {}".format(side, exc))
            return None
        hand = _Hand(side, serial, device)
        try:
            if not isinstance(device, sdk["WujiHand2"]):
                raise RuntimeError("{} is not a Wuji Hand 2".format(getattr(device, "serial_number", serial)))
            actual = str(device.serial_number).strip()
            if actual != serial:
                raise RuntimeError("serial {} does not match {}".format(actual, serial))
            reported = device.handedness().get()
            if not _is_side(reported, side):
                raise RuntimeError("reports handedness {}".format(reported))
            online = int(device.online_joints_count().get())
            if online != TOTAL_JOINTS:
                raise RuntimeError("{} joints online, not enabling".format(online))
            hand.state_sub = device.joint_states().subscribe()
            device.effort_limit().set(EFFORT_LIMIT_A[side])
            device.mit_params().set((MIT_KP, MIT_KD))
            device.enable()
            hand.enabled = True
            hand.publisher = device.joint_command().publish()
            diag = device.joint_diagnostics().subscribe()
            try:
                self._wait_enabled(device, diag, sdk["nid_to_index"])
            finally:
                try:
                    diag.close()
                except Exception:
                    pass
            self._read_start_pose(hand.state_sub, hand.cache, sdk["nid_to_index"])
            hand.command.set_hold(hand.cache.position)
            self._log("{}: enabled {}".format(side, actual))
            return hand
        except _Stopped:
            self._release_hand(hand)
            raise
        except Exception as exc:
            self._log_error("{}: {}".format(side, exc))
            self._release_hand(hand)
            return None

    def _tick(self, hand, ramp_steps, joint_command):
        self._check_stop()
        frame = _drain_latest(hand.state_sub)
        if frame is not None:
            _update_cache(hand.cache, frame, self._nid_to_index)
        self._publish_snapshot(hand)
        target = self._copy_target(hand.side)
        if target is not None:
            hand.goal = target
        before = hand.command.ramp_step
        position, effort = hand.command.step(hand.goal, ramp_steps)
        if hand.goal is not None and before == 0:
            self._log("{}: 1 s ramp to target".format(hand.side))
        if hand.goal is not None and before < ramp_steps and hand.command.ramp_step >= ramp_steps:
            self._log("{}: following".format(hand.side))
        hand.publisher.send(
            [
                joint_command(float(position[index]), 0.0, float(effort[index]))
                for index in range(TOTAL_JOINTS)
            ]
        )

    def _note_tick_error(self, hand, exc):
        now = time.monotonic()
        if now - hand.last_error < 1.0:
            return
        hand.last_error = now
        self._log_error("{}: {}".format(hand.side, exc))

    def _run(self):
        hands = []
        manager = None
        try:
            os.environ.setdefault("WUJI_TELEMETRY_DISABLE", "1")
            from wuji_sdk import JointCommand, SdkManager, WujiHand2

            sdk = {
                "WujiHand2": WujiHand2,
                "nid_to_index": WujiHand2.nid_to_joint_index,
            }
            self._nid_to_index = WujiHand2.nid_to_joint_index
            specs = load_hand_specs(self._config_path)
            manager = SdkManager.instance()
            for spec in specs:
                hand = self._connect_one(manager, spec, sdk)
                if hand is not None:
                    hands.append(hand)
            if not hands:
                self._log("no hand enabled")
                return
            ramp_steps = max(int(RAMP_SEC * CONTROL_HZ), 1)
            period = 1.0 / CONTROL_HZ
            while not self._stop.is_set():
                started = time.monotonic()
                for hand in hands:
                    try:
                        self._tick(hand, ramp_steps, JointCommand)
                    except _Stopped:
                        raise
                    except Exception as exc:
                        self._note_tick_error(hand, exc)
                remaining = period - (time.monotonic() - started)
                if remaining > 0 and self._stop.wait(remaining):
                    break
        except _Stopped:
            self._log("stop requested")
        except Exception as exc:
            self._log_error(str(exc))
        finally:
            for hand in hands:
                self._release_hand(hand)
            if manager is not None:
                try:
                    manager.disconnect_all()
                    self._log("disconnected")
                except Exception as exc:
                    self._log_error("disconnect failed: {}".format(exc))
            with self._lock:
                self._snapshots.clear()


def check_logic():
    """Check config parsing and the first-target ramp without opening a device."""
    specs = load_hand_specs(DEFAULT_CONFIG_PATH)
    if [item[0] for item in specs] != ["left", "right"]:
        raise AssertionError(specs)
    if specs[0][2] != "192.168.123.232:50001" or specs[1][2] != "192.168.123.233:50001":
        raise AssertionError(specs)
    if parse_joint_command([0.0] * 19) is not None:
        raise AssertionError("short position was accepted")
    if parse_joint_command([float("nan")] * TOTAL_JOINTS) is not None:
        raise AssertionError("non-finite position was accepted")
    position, effort = parse_joint_command([0.25] * TOTAL_JOINTS)
    if effort is not None or position[0] != 0.25:
        raise AssertionError("effort should default to absent")
    if parse_joint_command([0.0] * TOTAL_JOINTS, [0.0] * 19) is not None:
        raise AssertionError("short effort was accepted")

    command = _CommandState()
    command.set_hold([0.0] * TOTAL_JOINTS)
    steps = max(int(RAMP_SEC * CONTROL_HZ), 1)
    held, held_effort = command.step(None, steps)
    if held[0] != 0.0 or held_effort[0] != 0.0 or command.ramp_step != 0:
        raise AssertionError("hold before the first target changed the ramp")
    goal = [1.0] * TOTAL_JOINTS
    first, first_effort = command.step((goal, None), steps)
    if abs(first[0] - (1.0 / steps)) > 1e-6 or first_effort[0] != 0.0:
        raise AssertionError("first ramp step {}".format(first[0]))
    for _ in range(steps - 2):
        command.step((goal, None), steps)
    reached, _effort = command.step((goal, None), steps)
    if abs(reached[0] - 1.0) > 1e-6 or command.ramp_step != steps:
        raise AssertionError("ramp did not finish on the target")
    tracked, tracked_effort = command.step((goal, [0.5] * TOTAL_JOINTS), steps)
    if tracked[0] != 1.0 or tracked_effort[0] != 0.5:
        raise AssertionError("command after the ramp was still interpolated")
    moved, _moved_effort = command.step(([2.0] * TOTAL_JOINTS, None), steps)
    if moved[0] != 2.0 or command.ramp_step != steps:
        raise AssertionError("later targets should be followed immediately")
    print("wuji driver logic ok")


if __name__ == "__main__":
    check_logic()
