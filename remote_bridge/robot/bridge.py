#!/usr/bin/env python3
"""ZMQ-ROS2 Bridge for Unitree G1 + Dex3 hands.

Runs on the robot. Subscribes ROS2 state topics and forwards each one as its
own ZMQ frame and its own UDP datagram. Commands arrive on ZMQ and are
republished as ROS2 topics. Optional Wuji hands are read and commanded by
the hand driver; their state is uploaded by UDP only.

Uplink: /lowstate, /odommodestate, /dex3/left/state, /dex3/right/state,
rt/wuji/left/state, rt/wuji/right/state.
Downlink: rt/lowcmd, rt/dex3/left/cmd, rt/dex3/right/cmd.
Wuji commands use a separate SUB: rt/wuji/left/cmd, rt/wuji/right/cmd.
UDP state is one datagram per topic. lowstate has its own port and thread:
each ROS2 sample wakes the sender, which sends it at once. Odometry (about
20 Hz at the source) goes out once per new sample on both ZMQ and UDP;
hands go over UDP at 100 Hz.

Architecture:
    Robot                                       Host
    ┌─────────────────────────┐                 ┌─────────────────────────┐
    │  ROS2 (CycloneDDS)      │                 │  Control Loop           │
    │  ↕ rclpy node           │                 │                         │
    │  THIS SCRIPT            │  ←── ZMQ ──→    │                         │
    │  - PUB :5560 state      │                 │                         │
    │  - SUB :5561 cmd        │                 │                         │
    │  - UDP :5562 per topic  │  ─── UDP ──→    │  udp_receiver.py        │
    │  - UDP :5563 lowstate   │  ─── UDP ──→    │  (lowstate thread)      │
    └─────────────────────────┘                 └─────────────────────────┘

Requires sourced ROS 2, Unitree messages, and Dex3 hand messages.
Installation must not launch this module: it sends robot commands when run.
"""

import argparse
import importlib.util
import json
import math
import os
import signal
import socket
import struct
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import zmq

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from unitree_hg.msg import HandCmd, HandState, LowCmd, LowState, MotorCmd

try:
    from unitree_go.msg import SportModeState
    HAS_SPORT_MODE_STATE = True
except ImportError:
    SportModeState = None
    HAS_SPORT_MODE_STATE = False

# Keep unitree_sdk2py imports only for: (1) CRC over LowCmd, (2) one-shot MotionSwitcher
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC

# packet.py and wire.py both live next to this file.
_BRIDGE_DIR = os.path.dirname(os.path.abspath(__file__))
if _BRIDGE_DIR not in sys.path:
    sys.path.insert(0, _BRIDGE_DIR)
from packet import (
    HAND_JOINT_CAPACITY,
    TOPIC_WUJI_LEFT,
    TOPIC_WUJI_RIGHT,
    WujiHandState,
    pack_datagram,
)
from wire import (
    WUJI_CMD_TOPICS,
    deserialize_message,
    serialize_message,
)

_WUJI_STATE_TOPICS = (
    (TOPIC_WUJI_LEFT, "left"),
    (TOPIC_WUJI_RIGHT, "right"),
)
_WUJI_CMD_SIDE = {
    "rt/wuji/left/cmd": "left",
    "rt/wuji/right/cmd": "right",
}


def _load_wuji_driver():
    """Load the hand driver by path so the bridge does not import it unless enabled."""
    path = os.path.normpath(
        os.path.join(_BRIDGE_DIR, "..", "hands", "wuji_hand2", "driver.py")
    )
    spec = importlib.util.spec_from_file_location("wuji_hand2_driver", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WujiDriver

# Keep this much arrival history so each UDP slot can pick its own sample.
STATE_HISTORY_SEC = 0.1
STATE_HISTORY_DEPTH = 64
BRIDGE_STATS_PATH = "/tmp/onboardmimic-state-bridge-stats.json"
SEND_TOPICS = (
    "rt/lowstate",
    "rt/odommodestate",
    "rt/dex3/left/state",
    "rt/dex3/right/state",
)
RECV_TOPICS = (
    "rt/lowcmd",
    "rt/dex3/left/cmd",
    "rt/dex3/right/cmd",
    "action_token",
)


@dataclass
class BridgeConfig:
    state_port: int = 5560
    cmd_port: int = 5561
    udp_state_port: int = 5562
    loop_rate: float = 500.0
    enable_dex3: bool = True
    verbose: bool = False
    enable_udp_state: bool = True
    udp_target_ip: str = ""
    udp_rate: float = 100.0
    lowstate_udp_port: int = 5563
    enable_odometry: bool = True
    odometry_topic: str = "/odommodestate"
    enable_wuji: bool = False
    wuji_cmd_port: int = 5573


class Ros2Bridge(Node):
    """rclpy node holding all subscribers and publishers used by the bridge."""

    def __init__(self, config: BridgeConfig):
        super().__init__("zmq_ros2_bridge")
        self.config = config

        # Arrival history for the last 0.1 s. The UDP sender picks the sample
        # that was current at each slot instead of whatever arrived last.
        self._state_lock = threading.Lock()
        self._state_history = {
            "rt/lowstate": deque(),
            "rt/odommodestate": deque(),
            "rt/dex3/left/state": deque(),
            "rt/dex3/right/state": deque(),
        }
        # Newest lowstate not yet taken by the lowstate UDP sender.
        self.lowstate_cond = threading.Condition()
        self.lowstate_pending = None

        # BEST_EFFORT matches the firmware. Depth covers the 0.1 s window so a
        # short executor stall does not drop the samples we still need.
        state_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=STATE_HISTORY_DEPTH,
        )
        cmd_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Subscriptions: state in. Callbacks only cache; they do not rate-limit.
        self.create_subscription(LowState, "/lowstate", self._lowstate_cb, state_qos)
        if config.enable_dex3:
            self.create_subscription(
                HandState, "/dex3/left/state", self._left_hand_cb, state_qos
            )
            self.create_subscription(
                HandState, "/dex3/right/state", self._right_hand_cb, state_qos
            )
        if config.enable_odometry and HAS_SPORT_MODE_STATE:
            self.create_subscription(
                SportModeState,
                config.odometry_topic,
                self._odometry_cb,
                state_qos,
            )

        # Publishers: command out
        self.lowcmd_pub = self.create_publisher(LowCmd, "/lowcmd", cmd_qos)
        if config.enable_dex3:
            self.left_hand_cmd_pub = self.create_publisher(
                HandCmd, "/dex3/left/cmd", cmd_qos
            )
            self.right_hand_cmd_pub = self.create_publisher(
                HandCmd, "/dex3/right/cmd", cmd_qos
            )
        else:
            self.left_hand_cmd_pub = None
            self.right_hand_cmd_pub = None

    # --- Subscription callbacks ---
    def _record_state(self, topic: str, msg) -> None:
        now = time.monotonic()
        cutoff = now - STATE_HISTORY_SEC
        with self._state_lock:
            history = self._state_history[topic]
            history.append((now, msg))
            while history and history[0][0] < cutoff:
                history.popleft()

    def message_at(self, topic: str, slot: float):
        """Newest sample whose arrival time is at or before this UDP slot."""
        with self._state_lock:
            chosen = None
            for arrived, msg in self._state_history.get(topic, ()):
                if arrived <= slot:
                    chosen = msg
                else:
                    break
            return chosen

    def latest_message(self, topic: str):
        with self._state_lock:
            history = self._state_history.get(topic)
            if not history:
                return None
            return history[-1][1]

    def _lowstate_cb(self, msg: LowState):
        self._record_state("rt/lowstate", msg)
        with self.lowstate_cond:
            self.lowstate_pending = msg
            self.lowstate_cond.notify()

    def take_lowstate(self, timeout: float):
        """Wait for a lowstate newer than the last one taken, or None on timeout."""
        with self.lowstate_cond:
            if self.lowstate_pending is None:
                self.lowstate_cond.wait(timeout)
            msg = self.lowstate_pending
            self.lowstate_pending = None
            return msg

    def _left_hand_cb(self, msg: HandState):
        self._record_state("rt/dex3/left/state", msg)

    def _right_hand_cb(self, msg: HandState):
        self._record_state("rt/dex3/right/state", msg)

    def _odometry_cb(self, msg):
        self._record_state("rt/odommodestate", msg)


POSE_TOPIC = b"pose"
POSE_HEADER_SIZE = 1440
INFER_TOKEN_TOPIC = b"token"
INFER_TOKEN_HEADER_SIZE = 1280
INFER_TOKEN_DIM = 64
INFER_TOKEN_PORT = 5597
_PACKED_WIDTH = {"f32": 4, "f64": 8, "i32": 4, "i64": 8, "u8": 1, "bool": 1}


def infer_token_frame(message: bytes) -> Optional[bytes]:
    """Rebuild a Psi0 pose frame as the SONIC deploy's infer token frame.

    Psi0 sends ``pose`` + 1440-byte JSON header + fields, one of which is
    ``token_state`` (64 floats). g1_deploy_onnx_ref's ZmqTokenSubscriber reads
    ``token`` + 1280-byte JSON header + little-endian f32[64]. Returns None
    for anything that is not a finite 64-float token.
    """
    if not message.startswith(POSE_TOPIC):
        return None
    body = message[len(POSE_TOPIC):]
    if len(body) < POSE_HEADER_SIZE:
        return None
    try:
        header = json.loads(body[:POSE_HEADER_SIZE].split(b"\x00", 1)[0].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    fields = header.get("fields") if isinstance(header, dict) else None
    if not isinstance(fields, list):
        return None
    endian = ">" if header.get("endian") == "be" else "<"
    payload = body[POSE_HEADER_SIZE:]
    offset = 0
    for field in fields:
        if not isinstance(field, dict) or field.get("dtype") not in _PACKED_WIDTH:
            return None
        count = 1
        for dim in field.get("shape") or []:
            count *= int(dim)
        size = count * _PACKED_WIDTH[field["dtype"]]
        if field.get("name") == "token_state":
            if count != INFER_TOKEN_DIM or field["dtype"] not in ("f32", "f64"):
                return None
            if offset + size > len(payload):
                return None
            code = "f" if field["dtype"] == "f32" else "d"
            values = struct.unpack(
                endian + code * INFER_TOKEN_DIM, payload[offset:offset + size]
            )
            if not all(math.isfinite(value) for value in values):
                return None
            out_header = json.dumps(
                {
                    "v": 1,
                    "endian": "le",
                    "count": 1,
                    "fields": [
                        {"name": "token_state", "dtype": "f32", "shape": [INFER_TOKEN_DIM]}
                    ],
                },
                separators=(",", ":"),
            ).encode("utf-8")
            return (
                INFER_TOKEN_TOPIC
                + out_header.ljust(INFER_TOKEN_HEADER_SIZE, b"\x00")
                + struct.pack("<" + "f" * INFER_TOKEN_DIM, *values)
            )
        offset += size
    return None


class TeleopPackedRelay:
    """Forward already-shrunk packed teleop frames to the local deploy process.

    The workstation PUB connects to tcp://*:5571. Every frame is republished
    unchanged on tcp://127.0.0.1:5556. The token of each Psi0 pose frame is
    also republished on tcp://127.0.0.1:5597, where the OnboardMimic SONIC
    deploy's infer token SUB connects; its start/infer commands come from the
    OnboardMimic runtime on 16686, so command frames are not sent there.
    This is not the 5561 lowcmd channel.
    """

    def __init__(self, context: zmq.Context):
        self._context = context
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ingress: Optional[zmq.Socket] = None
        self._local: Optional[zmq.Socket] = None
        self._token: Optional[zmq.Socket] = None
        self._received = 0
        self._tokens = 0

    def start(self) -> bool:
        ingress = None
        local = None
        token = None
        try:
            ingress = self._context.socket(zmq.SUB)
            ingress.bind("tcp://*:5571")
            ingress.setsockopt(zmq.SUBSCRIBE, b"")
            ingress.setsockopt(zmq.RCVTIMEO, 200)
            ingress.setsockopt(zmq.RCVHWM, 100)
            local = self._context.socket(zmq.PUB)
            local.setsockopt(zmq.LINGER, 0)
            local.setsockopt(zmq.SNDHWM, 100)
            local.bind("tcp://127.0.0.1:5556")
            token = self._context.socket(zmq.PUB)
            token.setsockopt(zmq.LINGER, 0)
            token.setsockopt(zmq.SNDHWM, 10)
            token.bind(f"tcp://127.0.0.1:{INFER_TOKEN_PORT}")
        except zmq.ZMQError as exc:
            print(f"[Bridge] teleop relay bind failed: {exc}")
            for sock in (token, local, ingress):
                if sock is not None:
                    sock.close(linger=0)
            return False
        self._ingress = ingress
        self._local = local
        self._token = token
        self._thread = threading.Thread(
            target=self._loop, name="teleop-packed-relay", daemon=True
        )
        self._thread.start()
        print(
            "[Bridge] teleop relay tcp://*:5571 -> tcp://127.0.0.1:5556; "
            f"infer token -> tcp://127.0.0.1:{INFER_TOKEN_PORT} topic=token"
        )
        return True

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                message = self._ingress.recv()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break
            self._received += 1
            try:
                self._local.send(message, flags=zmq.NOBLOCK)
            except zmq.Again:
                pass
            except zmq.ZMQError:
                break
            frame = infer_token_frame(message)
            if frame is None:
                continue
            try:
                self._token.send(frame, flags=zmq.NOBLOCK)
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break
            self._tokens += 1

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        for name in ("_ingress", "_local", "_token"):
            sock = getattr(self, name)
            if sock is not None:
                sock.close(linger=0)
                setattr(self, name, None)

    @property
    def received(self) -> int:
        return self._received

    @property
    def tokens(self) -> int:
        return self._tokens


class LowstateUdpSender:
    """Send each new /lowstate sample on its own UDP port from its own thread.

    The ROS2 callback only hands the message over. If several samples arrive
    while one is being packed, only the newest is sent. A full send queue
    drops the datagram instead of waiting.
    """

    TOPIC = "rt/lowstate"

    def __init__(self, node: "Ros2Bridge", target_ip: str, port: int):
        self._node = node
        self._target = (target_ip, port)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._socket: Optional[socket.socket] = None
        self._sequence = 0
        self.sent = 0
        self.dropped = 0

    def start(self) -> bool:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 18)
            # DSCP EF puts the datagrams in the Wi-Fi WMM voice queue.
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, 0xB8)
            sock.setblocking(False)
        except OSError as exc:
            print(f"[Bridge] lowstate UDP init failed: {exc}")
            return False
        self._socket = sock
        self._thread = threading.Thread(
            target=self._loop, name="lowstate-udp", daemon=True
        )
        self._thread.start()
        print(
            f"[Bridge] lowstate UDP sender -> {self._target[0]}:{self._target[1]}"
        )
        return True

    def _loop(self) -> None:
        while not self._stop.is_set():
            msg = self._node.take_lowstate(0.2)
            if msg is None:
                continue
            try:
                data = pack_datagram(self.TOPIC, msg, self._sequence)
                self._socket.sendto(data, self._target)
            except (BlockingIOError, InterruptedError):
                self.dropped += 1
                continue
            except Exception:
                self.dropped += 1
                if self._stop.is_set():
                    break
                continue
            self._sequence = (self._sequence + 1) & 0xFFFFFFFF
            self.sent += 1

    def stop(self) -> None:
        self._stop.set()
        with self._node.lowstate_cond:
            self._node.lowstate_cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._socket is not None:
            self._socket.close()
            self._socket = None


class ZmqRos2Bridge:
    """Bridge between local ROS2 topics and remote ZMQ communication."""

    def __init__(self, config: BridgeConfig):
        self.config = config
        self.running = False

        self.context: Optional[zmq.Context] = None
        self.state_pub: Optional[zmq.Socket] = None
        self.cmd_sub: Optional[zmq.Socket] = None

        self.udp_socket: Optional[socket.socket] = None
        self.udp_target_addr: Optional[tuple] = None

        self.node: Optional[Ros2Bridge] = None
        self.spin_thread: Optional[threading.Thread] = None
        self.teleop_relay: Optional[TeleopPackedRelay] = None
        self.lowstate_sender: Optional[LowstateUdpSender] = None
        self.wuji_cmd_sub: Optional[zmq.Socket] = None
        self.wuji = None

        self.crc = CRC()

        # Cache last-received DDS-class LowCmd for high-rate publish (with CRC)
        self.last_lowcmd: Optional[LowCmd] = None

        self.stats = {
            "state_tx": 0,
            "cmd_rx": 0,
            "ros2_writes": 0,
            "errors": 0,
            "last_state_time": 0.0,
            "last_cmd_time": 0.0,
        }
        self.state_tx_by_topic = {}
        self.cmd_rx_by_topic = {}
        self.udp_seq = {}
        self.udp_tx_by_topic = {}

    def init_zmq(self) -> bool:
        try:
            self.context = zmq.Context()

            self.state_pub = self.context.socket(zmq.PUB)
            self.state_pub.bind(f"tcp://*:{self.config.state_port}")
            self.state_pub.setsockopt(zmq.SNDHWM, 1000)
            print(f"[Bridge] State PUB bound to tcp://*:{self.config.state_port}")

            self.cmd_sub = self.context.socket(zmq.SUB)
            self.cmd_sub.bind(f"tcp://*:{self.config.cmd_port}")
            self.cmd_sub.setsockopt(zmq.RCVTIMEO, 1)
            self.cmd_sub.setsockopt(zmq.RCVHWM, 10)
            self.cmd_sub.setsockopt(zmq.CONFLATE, 1)
            self.cmd_sub.setsockopt_string(zmq.SUBSCRIBE, "rt/lowcmd")
            self.cmd_sub.setsockopt_string(zmq.SUBSCRIBE, "rt/dex3/left/cmd")
            self.cmd_sub.setsockopt_string(zmq.SUBSCRIBE, "rt/dex3/right/cmd")
            print(f"[Bridge] Command SUB bound to tcp://*:{self.config.cmd_port}")
            self.teleop_relay = TeleopPackedRelay(self.context)
            if not self.teleop_relay.start():
                self.teleop_relay = None
            return True
        except zmq.ZMQError as e:
            print(f"[Bridge] ZMQ init error: {e}")
            return False

    def init_udp(self, target_ip: str) -> bool:
        try:
            self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 18)
            # A full wlan queue must drop a datagram, not stall the lowcmd loop.
            self.udp_socket.setblocking(False)
            self.udp_target_addr = (target_ip, self.config.udp_state_port)
            print(
                f"[Bridge] UDP state sender initialized, target: "
                f"{target_ip}:{self.config.udp_state_port}"
            )
            return True
        except Exception as e:
            print(f"[Bridge] UDP init error: {e}")
            return False

    def init_lowstate_udp(self, target_ip: str) -> bool:
        if self.node is None:
            return False
        sender = LowstateUdpSender(self.node, target_ip, self.config.lowstate_udp_port)
        if not sender.start():
            return False
        self.lowstate_sender = sender
        return True

    def _stop_lowstate_udp(self):
        if self.lowstate_sender is not None:
            self.lowstate_sender.stop()
            self.lowstate_sender = None

    def init_wuji(self) -> bool:
        """Bind the Wuji command socket and start the hand driver thread."""
        if self.context is None:
            print("[Bridge] Wuji init failed: ZMQ is not ready")
            return False
        sock = None
        try:
            sock = self.context.socket(zmq.SUB)
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.RCVHWM, 100)
            for topic in WUJI_CMD_TOPICS:
                sock.setsockopt_string(zmq.SUBSCRIBE, topic)
            sock.bind(f"tcp://*:{self.config.wuji_cmd_port}")
        except zmq.ZMQError as exc:
            print(f"[Bridge] Wuji command SUB bind failed: {exc}")
            if sock is not None:
                sock.close(linger=0)
            return False
        self.wuji_cmd_sub = sock
        driver = None
        try:
            driver = _load_wuji_driver()()
            if not driver.start():
                raise RuntimeError("driver did not start")
        except Exception as exc:
            print(f"[Bridge] Wuji driver init failed: {exc}")
            if driver is not None:
                driver.close()
            self.wuji = None
            self._close_wuji_socket()
            return False
        self.wuji = driver
        print(
            f"[Bridge] Wuji command SUB bound to tcp://*:{self.config.wuji_cmd_port}"
        )
        return True

    def _close_wuji_socket(self):
        if self.wuji_cmd_sub is not None:
            self.wuji_cmd_sub.close(linger=0)
            self.wuji_cmd_sub = None

    def _close_wuji(self):
        driver = self.wuji
        if driver is not None:
            driver.close()
        self._close_wuji_socket()

    def init_ros2(self) -> bool:
        try:
            if not rclpy.ok():
                rclpy.init()
            self.node = Ros2Bridge(self.config)
            self.spin_thread = threading.Thread(
                target=rclpy.spin, args=(self.node,), daemon=True
            )
            self.spin_thread.start()
            sub_summary = "/lowstate"
            if self.config.enable_dex3:
                sub_summary += " /dex3/left/state /dex3/right/state"
            if self.config.enable_odometry:
                if HAS_SPORT_MODE_STATE:
                    sub_summary += f" {self.config.odometry_topic}"
                else:
                    print(
                        "[Bridge] Warning: odometry requested but "
                        "unitree_go/SportModeState is unavailable; "
                        "fixed-R0 moving-base control will not start."
                    )
            print(f"[Bridge] ROS2 node initialized; subscribed: {sub_summary}")
            return True
        except Exception as e:
            print(f"[Bridge] ROS2 init error: {e}")
            return False

    def send_udp_hands(self, slot: float) -> None:
        """Send Dex3 and Wuji state for this hand slot, one topic per datagram."""
        if not self.udp_socket or not self.udp_target_addr or self.node is None:
            return
        if self.config.enable_dex3:
            for topic in ("rt/dex3/left/state", "rt/dex3/right/state"):
                msg = self.node.message_at(topic, slot)
                if msg is not None:
                    self._send_udp_topic(topic, msg)
        if not self.config.enable_wuji or self.wuji is None:
            return
        for topic, side in _WUJI_STATE_TOPICS:
            sample = self.wuji.latest(side)
            if sample is None:
                continue
            position, velocity, effort, timestamp_us = sample
            self._send_udp_topic(
                topic,
                WujiHandState(
                    timestamp_us=timestamp_us,
                    position=position,
                    velocity=velocity,
                    effort=effort,
                ),
            )

    def _send_udp_topic(self, topic: str, msg) -> None:
        sequence = self.udp_seq.get(topic, 0)
        try:
            data = pack_datagram(topic, msg, sequence)
            self.udp_socket.sendto(data, self.udp_target_addr)
        except Exception as exc:
            self.stats["errors"] += 1
            if self.config.verbose:
                print(f"[Bridge] UDP send error ({topic}): {exc}")
            return
        self.udp_seq[topic] = (sequence + 1) & 0xFFFFFFFF
        self.udp_tx_by_topic[topic] = self.udp_tx_by_topic.get(topic, 0) + 1

    def publish_state_zmq(self, topic: str, msg) -> None:
        try:
            data = serialize_message(topic, msg)
            self.state_pub.send_multipart(
                [topic.encode("utf-8"), data], zmq.NOBLOCK
            )
            self._count_state_tx(topic)
        except zmq.ZMQError as e:
            self.stats["errors"] += 1
            if self.config.verbose:
                print(f"[Bridge] State publish error: {e}")
        except Exception as e:
            self.stats["errors"] += 1
            if self.config.verbose:
                print(f"[Bridge] State serialize error ({topic}): {e}")

    def _count_state_tx(self, topic: str) -> None:
        self.stats["state_tx"] += 1
        self.state_tx_by_topic[topic] = self.state_tx_by_topic.get(topic, 0) + 1
        self.stats["last_state_time"] = time.time()

    def receive_command(self) -> Optional[tuple]:
        try:
            parts = self.cmd_sub.recv_multipart(zmq.NOBLOCK)
            if len(parts) >= 2:
                topic = parts[0].decode("utf-8")
                data = parts[1]
                self.stats["cmd_rx"] += 1
                self.cmd_rx_by_topic[topic] = self.cmd_rx_by_topic.get(topic, 0) + 1
                self.stats["last_cmd_time"] = time.time()
                return topic, data
        except zmq.Again:
            pass
        except zmq.ZMQError as e:
            self.stats["errors"] += 1
            if self.config.verbose:
                print(f"[Bridge] Command receive error: {e}")
        return None

    def receive_wuji_command(self) -> Optional[tuple]:
        """Return the next Wuji command, or None when that socket is empty."""
        if self.wuji_cmd_sub is None:
            return None
        try:
            parts = self.wuji_cmd_sub.recv_multipart(zmq.NOBLOCK)
            if len(parts) >= 2:
                topic = parts[0].decode("utf-8")
                data = parts[1]
                self.stats["cmd_rx"] += 1
                self.cmd_rx_by_topic[topic] = self.cmd_rx_by_topic.get(topic, 0) + 1
                self.stats["last_cmd_time"] = time.time()
                return topic, data
        except zmq.Again:
            pass
        except zmq.ZMQError as exc:
            self.stats["errors"] += 1
            if self.config.verbose:
                print(f"[Bridge] Wuji command receive error: {exc}")
        return None

    def forward_wuji_command(self, topic: str, data: bytes):
        """Keep the newest finite target. The driver repeats it at its own rate."""
        side = _WUJI_CMD_SIDE.get(topic)
        if side is None or self.wuji is None:
            return
        try:
            msg = deserialize_message(topic, data)
            if not self.wuji.set_command(side, msg.position, msg.effort):
                self.stats["errors"] += 1
        except Exception as exc:
            self.stats["errors"] += 1
            if self.config.verbose:
                print(f"[Bridge] Wuji command error ({topic}): {exc}")

    def forward_command(self, topic: str, data: bytes):
        try:
            msg = deserialize_message(topic, data)

            if topic == "rt/lowcmd":
                ros2_cmd = LowCmd()
                ros2_cmd.mode_pr = int(msg.mode_pr)
                ros2_cmd.mode_machine = int(msg.mode_machine)
                for i in range(min(len(msg.motor_cmd), 35)):
                    ros2_cmd.motor_cmd[i].mode = int(msg.motor_cmd[i].mode)
                    ros2_cmd.motor_cmd[i].q = float(msg.motor_cmd[i].q)
                    ros2_cmd.motor_cmd[i].dq = float(msg.motor_cmd[i].dq)
                    ros2_cmd.motor_cmd[i].tau = float(msg.motor_cmd[i].tau)
                    ros2_cmd.motor_cmd[i].kp = float(msg.motor_cmd[i].kp)
                    ros2_cmd.motor_cmd[i].kd = float(msg.motor_cmd[i].kd)
                    ros2_cmd.motor_cmd[i].reserve = int(msg.motor_cmd[i].reserve)
                for i in range(min(len(msg.reserve), 4)):
                    ros2_cmd.reserve[i] = int(msg.reserve[i])
                self.last_lowcmd = ros2_cmd  # written at high rate by main loop

            elif (
                topic == "rt/dex3/left/cmd"
                and self.node
                and self.node.left_hand_cmd_pub
            ):
                self.node.left_hand_cmd_pub.publish(self._hand_cmd_from_zmq(msg))
                self.stats["ros2_writes"] += 1

            elif (
                topic == "rt/dex3/right/cmd"
                and self.node
                and self.node.right_hand_cmd_pub
            ):
                self.node.right_hand_cmd_pub.publish(self._hand_cmd_from_zmq(msg))
                self.stats["ros2_writes"] += 1

        except Exception as e:
            self.stats["errors"] += 1
            if self.config.verbose:
                print(f"[Bridge] Forward command error ({topic}): {e}")

    def _publish_lowcmd_with_crc(self):
        """Compute CRC over LowCmd via DDS struct and publish to ROS2 /lowcmd."""
        if self.last_lowcmd is None or self.node is None:
            return
        # This intentionally allocates a fresh DDS object every tick. Reusing it
        # was part of the bridge optimization reverted after unsafe real-robot
        # motion (9ceaff6).
        dds = unitree_hg_msg_dds__LowCmd_()
        ros = self.last_lowcmd
        dds.mode_pr = ros.mode_pr
        dds.mode_machine = ros.mode_machine
        for i in range(35):
            dds.motor_cmd[i].mode = ros.motor_cmd[i].mode
            dds.motor_cmd[i].q = ros.motor_cmd[i].q
            dds.motor_cmd[i].dq = ros.motor_cmd[i].dq
            dds.motor_cmd[i].tau = ros.motor_cmd[i].tau
            dds.motor_cmd[i].kp = ros.motor_cmd[i].kp
            dds.motor_cmd[i].kd = ros.motor_cmd[i].kd
            dds.motor_cmd[i].reserve = ros.motor_cmd[i].reserve
        for i in range(4):
            dds.reserve[i] = ros.reserve[i]
        crc_value = self.crc.Crc(dds)
        ros.crc = int(crc_value)
        self.node.lowcmd_pub.publish(ros)
        self.stats["ros2_writes"] += 1

    def _hand_cmd_from_zmq(self, msg) -> HandCmd:
        """Copy up to 40 joints and the reserve field. Do not pad missing joints."""
        ros2_cmd = HandCmd()
        count = min(len(msg.motor_cmd), HAND_JOINT_CAPACITY)
        motors = []
        for index in range(count):
            src = msg.motor_cmd[index]
            dst = MotorCmd()
            dst.mode = int(src.mode)
            dst.q = float(src.q)
            dst.dq = float(src.dq)
            dst.tau = float(src.tau)
            dst.kp = float(src.kp)
            dst.kd = float(src.kd)
            dst.reserve = int(getattr(src, "reserve", 0))
            motors.append(dst)
        ros2_cmd.motor_cmd = motors
        reserve = list(getattr(msg, "reserve", []))
        for index in range(min(len(reserve), 4)):
            ros2_cmd.reserve[index] = int(reserve[index])
        return ros2_cmd

    @staticmethod
    def _format_topic_stats(counts, rate=False) -> str:
        """Format per-topic state counts in a stable topic order."""
        order = (
            "rt/lowstate",
            "rt/odommodestate",
            "rt/dex3/left/state",
            "rt/dex3/right/state",
            "rt/wuji/left/state",
            "rt/wuji/right/state",
        )
        ordered = [topic for topic in order if topic in counts]
        ordered.extend(sorted(set(counts) - set(ordered)))
        if rate:
            return ", ".join(f"{topic} {counts[topic]:.0f}Hz" for topic in ordered)
        return ", ".join(f"{topic} {counts[topic]}" for topic in ordered)

    def _write_rate_file(self, dt, previous_state, previous_udp, previous_cmd, previous_teleop):
        """Publish one-second send and receive rates for the console."""
        def hz(current, previous):
            if dt <= 0:
                return 0.0
            return round(max(0.0, (current - previous) / dt), 1)

        teleop_total = self.teleop_relay.received if self.teleop_relay is not None else 0
        payload = {
            "send": [
                {
                    "topic": topic,
                    "zmq_hz": hz(self.state_tx_by_topic.get(topic, 0), previous_state.get(topic, 0)),
                    "udp_hz": hz(self.udp_tx_by_topic.get(topic, 0), previous_udp.get(topic, 0)),
                }
                for topic in self._send_topics()
            ],
            "receive": [
                {
                    "topic": topic,
                    "hz": hz(
                        teleop_total if topic == "action_token" else self.cmd_rx_by_topic.get(topic, 0),
                        previous_teleop if topic == "action_token" else previous_cmd.get(topic, 0),
                    ),
                }
                for topic in self._recv_topics()
            ],
        }
        temporary = BRIDGE_STATS_PATH + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        os.replace(temporary, BRIDGE_STATS_PATH)

    def _send_topics(self):
        topics = list(SEND_TOPICS)
        if self.config.enable_wuji:
            topics.extend(topic for topic, _side in _WUJI_STATE_TOPICS)
        return topics

    def _recv_topics(self):
        topics = list(RECV_TOPICS)
        if self.config.enable_wuji:
            topics.extend(WUJI_CMD_TOPICS)
        return topics

    def run(self):
        print("[Bridge] Starting main loop...")
        self.running = True
        loop_period = 1.0 / self.config.loop_rate
        last_stat_time = time.time()
        last_rate_time = last_stat_time
        rate_state = {}
        rate_udp = {}
        rate_cmd = {}
        rate_teleop = 0
        zmq_send_interval = 1.0 / 500.0
        last_zmq_send_time = 0.0
        hand_interval = 1.0 / self.config.udp_rate
        next_hand_slot = time.monotonic()

        # IDs of dex3 state we last published, to avoid resending unchanged frames
        last_left_hand_id = None
        last_right_hand_id = None
        # Odometry is about 20 Hz at the source; each sample goes out once.
        # Holding the object keeps its identity from being reused.
        last_odom_zmq = None
        last_odom_udp = None

        while self.running:
            loop_start = time.time()

            # lowstate has its own sender thread. Hands use the newest due
            # slot and take the sample that had arrived by that slot.
            now = time.time()
            mono = time.monotonic()
            if self.config.enable_udp_state and self.udp_socket:
                if self.config.enable_odometry and self.node is not None:
                    odometry = self.node.latest_message("rt/odommodestate")
                    if odometry is not None and odometry is not last_odom_udp:
                        self._send_udp_topic("rt/odommodestate", odometry)
                        last_odom_udp = odometry
                if mono >= next_hand_slot:
                    missed = int((mono - next_hand_slot) / hand_interval)
                    slot = next_hand_slot + missed * hand_interval
                    next_hand_slot = slot + hand_interval
                    self.send_udp_hands(slot)

            # ZMQ rate-limited (500Hz) send for the cached lowstate. Keep all
            # ZMQ socket access on this thread; callback-thread publishing was
            # part of the unsafe bridge optimization reverted by 9ceaff6.
            if now - last_zmq_send_time >= zmq_send_interval:
                last_zmq_send_time = now
                if self.node is not None:
                    lowstate = self.node.latest_message("rt/lowstate")
                    if lowstate is not None:
                        self.publish_state_zmq("rt/lowstate", lowstate)
            if self.config.enable_odometry and self.node is not None:
                odometry = self.node.latest_message("rt/odommodestate")
                if odometry is not None and odometry is not last_odom_zmq:
                    self.publish_state_zmq("rt/odommodestate", odometry)
                    last_odom_zmq = odometry

            # Hand state: send only on new frame (lower rate, identity by Python id())
            if self.node is not None:
                left_hand = self.node.latest_message("rt/dex3/left/state")
                if left_hand is not None and id(left_hand) != last_left_hand_id:
                    self.publish_state_zmq("rt/dex3/left/state", left_hand)
                    last_left_hand_id = id(left_hand)
                right_hand = self.node.latest_message("rt/dex3/right/state")
                if right_hand is not None and id(right_hand) != last_right_hand_id:
                    self.publish_state_zmq("rt/dex3/right/state", right_hand)
                    last_right_hand_id = id(right_hand)

            # Drain the non-blocking command queue and retain the newest message
            # for each topic before forwarding.
            latest_cmds = {}
            while True:
                cmd_result = self.receive_command()
                if cmd_result:
                    topic, data = cmd_result
                    latest_cmds[topic] = (topic, data)
                else:
                    break
            for topic, data in latest_cmds.values():
                self.forward_command(topic, data)

            # Wuji has its own socket. CONFLATE on the lowcmd socket would
            # otherwise keep only one message and drop the hand command.
            latest_wuji = {}
            while True:
                wuji_cmd = self.receive_wuji_command()
                if wuji_cmd:
                    topic, data = wuji_cmd
                    latest_wuji[topic] = data
                else:
                    break
            for topic, data in latest_wuji.items():
                self.forward_wuji_command(topic, data)

            # High-rate lowcmd repeat (CRC computed each time)
            if self.last_lowcmd is not None:
                self._publish_lowcmd_with_crc()

            # One-second rates for the console. Kept apart from the 5s log baselines.
            now = time.time()
            if self.lowstate_sender is not None:
                self.udp_tx_by_topic["rt/lowstate"] = self.lowstate_sender.sent
            if now - last_rate_time >= 1.0:
                self._write_rate_file(
                    now - last_rate_time, rate_state, rate_udp, rate_cmd, rate_teleop
                )
                rate_state = dict(self.state_tx_by_topic)
                rate_udp = dict(self.udp_tx_by_topic)
                rate_cmd = dict(self.cmd_rx_by_topic)
                rate_teleop = (
                    self.teleop_relay.received if self.teleop_relay is not None else 0
                )
                last_rate_time = now

            # Stats every 5s
            if now - last_stat_time > 5.0:
                dt = now - last_stat_time
                ros2_rate = (
                    self.stats["ros2_writes"] - getattr(self, "_last_ros2", 0)
                ) / dt
                cmd_rate = (self.stats["cmd_rx"] - getattr(self, "_last_cmd", 0)) / dt
                state_rate = (
                    self.stats["state_tx"] - getattr(self, "_last_state", 0)
                ) / dt
                previous_topics = getattr(self, "_last_state_by_topic", {})
                topic_rates = {
                    topic: (total - previous_topics.get(topic, 0)) / dt
                    for topic, total in self.state_tx_by_topic.items()
                }
                teleop_total = (
                    self.teleop_relay.received if self.teleop_relay is not None else 0
                )
                teleop_rate = (teleop_total - getattr(self, "_last_teleop", 0)) / dt
                token_total = (
                    self.teleop_relay.tokens if self.teleop_relay is not None else 0
                )
                token_rate = (token_total - getattr(self, "_last_token", 0)) / dt
                self._last_token = token_total
                previous_udp = getattr(self, "_last_udp_by_topic", {})
                udp_rates = {
                    topic: (total - previous_udp.get(topic, 0)) / dt
                    for topic, total in self.udp_tx_by_topic.items()
                }
                self._last_ros2 = self.stats["ros2_writes"]
                self._last_cmd = self.stats["cmd_rx"]
                self._last_state = self.stats["state_tx"]
                self._last_teleop = teleop_total
                self._last_state_by_topic = dict(self.state_tx_by_topic)
                self._last_udp_by_topic = dict(self.udp_tx_by_topic)
                topic_rates_text = self._format_topic_stats(topic_rates, rate=True)
                topic_totals_text = self._format_topic_stats(self.state_tx_by_topic)
                udp_rates_text = self._format_topic_stats(udp_rates, rate=True)
                state_rate_text = f"{state_rate:.0f}Hz"
                state_total_text = str(self.stats["state_tx"])
                if topic_rates_text:
                    state_rate_text += f" ({topic_rates_text})"
                if topic_totals_text:
                    state_total_text += f" ({topic_totals_text})"
                print(
                    f"[Bridge] state_tx: {state_rate_text}, udp_tx: {udp_rates_text or '0Hz'}, "
                    f"cmd_rx: {cmd_rate:.0f}Hz, ros2_writes: {ros2_rate:.0f}Hz, "
                    f"teleop_rx: {teleop_rate:.0f}Hz, infer_token_tx: {token_rate:.0f}Hz | "
                    f"totals: state={state_total_text}, "
                    f"cmd={self.stats['cmd_rx']}, ros2={self.stats['ros2_writes']}, "
                    f"teleop={teleop_total}, err={self.stats['errors']}, "
                    f"lowstate_drop={self.lowstate_sender.dropped if self.lowstate_sender else 0}"
                )
                last_stat_time = now

            elapsed = time.time() - loop_start
            if elapsed < loop_period:
                time.sleep(loop_period - elapsed)

    def stop(self):
        print("[Bridge] Stopping...")
        self.running = False
        self._stop_lowstate_udp()
        self._close_wuji()
        if self.teleop_relay is not None:
            self.teleop_relay.stop()
            self.teleop_relay = None

    def cleanup(self):
        self._stop_lowstate_udp()
        self._close_wuji()
        if self.teleop_relay is not None:
            self.teleop_relay.stop()
            self.teleop_relay = None
        if self.state_pub:
            self.state_pub.close()
        if self.cmd_sub:
            self.cmd_sub.close()
        if self.context:
            self.context.term()
        if self.node is not None:
            self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _release_motion_switcher():
    """Best-effort: ask Unitree main service to release any active control mode."""
    try:
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
            MotionSwitcherClient,
        )
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize

        # ChannelFactoryInitialize is a no-op if rclpy already initialized CycloneDDS;
        # we still try, to support standalone invocation.
        try:
            ChannelFactoryInitialize(
                0, os.environ.get("UNITREE_NETWORK_INTERFACE", "eth0")
            )
        except Exception:
            pass
        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        for _ in range(5):
            status, result = msc.CheckMode()
            mode_name = (result or {}).get("name", "")
            if mode_name:
                print(f"[Bridge] Found active mode: '{mode_name}', releasing...")
                msc.ReleaseMode()
                time.sleep(1)
            else:
                print("[Bridge] No active control mode")
                return
    except Exception as e:
        print(f"[Bridge] Warning: Could not check/release control mode: {e}")


def main():
    parser = argparse.ArgumentParser(description="ZMQ-ROS2 Bridge for Unitree G1 + Dex3")
    parser.add_argument("--check", action="store_true", help="Check imported dependencies without opening sockets or initializing ROS")
    parser.add_argument("--enable-control", action="store_true", help="Explicitly enable live robot command forwarding")
    parser.add_argument("--state-port", type=int, default=5560)
    parser.add_argument("--cmd-port", type=int, default=5561)
    parser.add_argument("--rate", type=float, default=500.0, help="Main loop rate Hz")
    parser.add_argument("--no-dex3", action="store_true", help="Disable dex3 hand bridging")
    parser.add_argument("--no-release-mode", action="store_true", help="Skip MotionSwitcher release")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--udp-target", type=str, default="", help="Target IP for UDP state")
    parser.add_argument("--udp-port", type=int, default=5562)
    parser.add_argument("--no-udp", action="store_true")
    parser.add_argument("--udp-rate", type=float, default=100.0, help="UDP rate Hz for hand state")
    parser.add_argument("--lowstate-udp-port", type=int, default=5563, help="UDP port for the dedicated lowstate stream")
    parser.add_argument(
        "--enable-wuji",
        action="store_true",
        help="Read both Wuji hands and accept their ZMQ joint commands",
    )
    parser.add_argument(
        "--wuji-cmd-port",
        type=int,
        default=5573,
        help="ZMQ SUB port for rt/wuji/left/cmd and rt/wuji/right/cmd",
    )
    parser.add_argument(
        "--no-odometry",
        action="store_true",
        help="Disable /odommodestate -> rt/odommodestate forwarding",
    )
    parser.add_argument(
        "--odometry-topic",
        default="/odommodestate",
        help="ROS2 unitree_go/SportModeState topic for rt/odommodestate",
    )
    args = parser.parse_args()
    if args.check:
        if not HAS_SPORT_MODE_STATE:
            parser.error("Unitree state messages must be built and sourced")
        try:
            CRC().Crc(unitree_hg_msg_dds__LowCmd_())
        except (OSError, TypeError) as exc:
            parser.error(f"Unitree native CRC check failed: {exc}; install the SDK in editable mode")
        print("Bridge dependencies and native CRC verified; no ROS node, network or hardware initialized.")
        return
    if not args.enable_control:
        parser.error("Live robot control requires --enable-control; use --check for installation verification")

    config = BridgeConfig(
        state_port=args.state_port,
        cmd_port=args.cmd_port,
        udp_state_port=args.udp_port,
        loop_rate=args.rate,
        enable_dex3=not args.no_dex3,
        verbose=args.verbose,
        enable_udp_state=not args.no_udp and bool(args.udp_target),
        udp_target_ip=args.udp_target,
        udp_rate=args.udp_rate,
        lowstate_udp_port=args.lowstate_udp_port,
        enable_odometry=not args.no_odometry,
        odometry_topic=args.odometry_topic,
        enable_wuji=args.enable_wuji,
        wuji_cmd_port=args.wuji_cmd_port,
    )

    bridge = ZmqRos2Bridge(config)

    def signal_handler(_sig, _frame):
        print("\n[Bridge] Received shutdown signal")
        bridge.stop()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    if not bridge.init_zmq():
        print("[Bridge] Failed to initialize ZMQ")
        sys.exit(1)
    # Release MotionSwitcher BEFORE init_ros2: rclpy locks CycloneDDS domain 0,
    # after which unitree_sdk2py.ChannelFactoryInitialize fails. When invoked via
    # robot_services.sh, --no-release-mode is set and release is done in a
    # short-lived subprocess instead (so the domain is freed before rclpy starts).
    if not args.no_release_mode:
        print("[Bridge] Checking and releasing control mode...")
        _release_motion_switcher()
    if not bridge.init_ros2():
        print("[Bridge] Failed to initialize ROS2")
        bridge.cleanup()
        sys.exit(1)
    if config.enable_udp_state and config.udp_target_ip:
        if not bridge.init_udp(config.udp_target_ip):
            print("[Bridge] Warning: UDP init failed, continuing without UDP")
            config.enable_udp_state = False
        else:
            print(
                f"[Bridge] UDP state transmission enabled to "
                f"{config.udp_target_ip}:{config.udp_state_port}"
            )
        if config.enable_udp_state and not bridge.init_lowstate_udp(config.udp_target_ip):
            print("[Bridge] Warning: lowstate UDP init failed, continuing without it")
    if config.enable_wuji and not bridge.init_wuji():
        print("[Bridge] Warning: Wuji init failed, continuing without Wuji")
        config.enable_wuji = False

    try:
        bridge.run()
    finally:
        bridge.cleanup()
        print("[Bridge] Shutdown complete")


if __name__ == "__main__":
    main()
