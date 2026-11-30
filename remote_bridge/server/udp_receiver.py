#!/usr/bin/env python3
"""Receive one-topic UDP state datagrams and forward them to the Psi0 client.

Each datagram is a single topic produced by remote_bridge/robot/packet.py. This process
does not need ROS. Hand motor lists are trimmed to the joint count in the
packet, so the 40 reserved slots are not returned as empty joints.

Joint state is republished as one g1_debug msgpack message. Odometry is
republished as a Unitree DDS SportModeState on rt/odommodestate. Values stay in
the order they arrived on UDP.

Psi0 pose and command frames are subscribed on a side thread. A pose frame must
carry a 64-float token. Joint fields in that frame are not interpreted; the
original bytes are sent unchanged as one ZMQ message to the G1 relay.
"""

import argparse
import json
import math
import os
import socket
import struct
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence

import msgpack
import zmq

# packet.py stays next to the robot bridge.
_ROBOT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robot")
if _ROBOT_DIR not in sys.path:
    sys.path.insert(0, _ROBOT_DIR)
from packet import (
    TOPIC_LEFT_HAND,
    TOPIC_LOWSTATE,
    TOPIC_ODOM,
    TOPIC_RIGHT_HAND,
    UDP_TOPICS,
    unpack_datagram,
)
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
from unitree_sdk2py.idl.default import unitree_go_msg_dds__SportModeState_
from unitree_sdk2py.idl.unitree_go.msg.dds_._SportModeState_ import SportModeState_

BODY_JOINTS = 29
HAND_JOINTS = 7
HEADER_SIZE = 1440
TOKEN_DIM = 64
POSE_TOPIC = b"pose"
COMMAND_TOPIC = b"command"
ACTION_KINDS = ("token", "command")
_PACKED_WIDTH = {"f32": 4, "f64": 8, "i32": 4, "i64": 8, "u8": 1, "bool": 1}


def _joint_q(message, count: int) -> Optional[List[float]]:
    motors = list(message.motor_state)
    if len(motors) < count:
        return None
    return [float(motor.q) for motor in motors[:count]]


def _sport_sample(message) -> SportModeState_:
    """Copy one UDP odometry message into the DDS sample the client subscribes to."""
    sample = unitree_go_msg_dds__SportModeState_()
    sample.stamp.sec = int(message.stamp.sec)
    sample.stamp.nanosec = int(message.stamp.nanosec)
    sample.error_code = int(message.error_code)
    imu = message.imu_state
    sample.imu_state.quaternion = [float(value) for value in imu.quaternion]
    sample.imu_state.gyroscope = [float(value) for value in imu.gyroscope]
    sample.imu_state.accelerometer = [float(value) for value in imu.accelerometer]
    sample.imu_state.rpy = [float(value) for value in imu.rpy]
    sample.imu_state.temperature = max(0, min(255, int(imu.temperature)))
    sample.mode = int(message.mode) & 0xFF
    sample.progress = float(message.progress)
    sample.gait_type = int(message.gait_type) & 0xFF
    sample.foot_raise_height = float(message.foot_raise_height)
    sample.position = [float(value) for value in message.position]
    sample.body_height = float(message.body_height)
    sample.velocity = [float(value) for value in message.velocity]
    sample.yaw_speed = float(message.yaw_speed)
    sample.range_obstacle = [float(value) for value in message.range_obstacle]
    sample.foot_force = [int(value) for value in message.foot_force]
    sample.foot_position_body = [float(value) for value in message.foot_position_body]
    sample.foot_speed_body = [float(value) for value in message.foot_speed_body]
    return sample


class UdpStateReceiver:
    """Bind a UDP port and unpack one message per datagram."""

    def __init__(self, bind: str = "0.0.0.0", port: int = 5562):
        self.bind = bind
        self.port = port
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.socket.bind((bind, port))
        self.socket.settimeout(0.5)
        self.counts: Dict[str, int] = {topic: 0 for topic in UDP_TOPICS}

    def close(self) -> None:
        self.socket.close()

    def recv(self, timeout: Optional[float] = None):
        """Return (topic, sequence, message), or None on timeout."""
        if timeout is not None:
            self.socket.settimeout(timeout)
        try:
            data, _addr = self.socket.recvfrom(65535)
        except socket.timeout:
            return None
        topic, sequence, message = unpack_datagram(data)
        self.counts[topic] = self.counts.get(topic, 0) + 1
        return topic, sequence, message


class G1DebugPublisher:
    """Publish the three joint arrays the Psi0 client reads from g1_debug."""

    def __init__(self, port: int, topic: str):
        self._prefix = topic.encode("utf-8")
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PUB)
        self._socket.setsockopt(zmq.SNDHWM, 10)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.bind(f"tcp://*:{port}")
        self._body: Optional[List[float]] = None
        self._left: Optional[List[float]] = None
        self._right: Optional[List[float]] = None
        self.published = 0

    def close(self) -> None:
        self._socket.close(linger=0)
        self._context.term()

    def update(self, topic: str, message) -> bool:
        """Store one topic. A lowstate sample is sent once both hands exist."""
        if topic == TOPIC_LOWSTATE:
            body = _joint_q(message, BODY_JOINTS)
            if body is None:
                return False
            self._body = body
        elif topic == TOPIC_LEFT_HAND:
            left = _joint_q(message, HAND_JOINTS)
            if left is None:
                return False
            self._left = left
            return False
        elif topic == TOPIC_RIGHT_HAND:
            right = _joint_q(message, HAND_JOINTS)
            if right is None:
                return False
            self._right = right
            return False
        else:
            return False
        if self._body is None or self._left is None or self._right is None:
            return False
        payload = msgpack.packb(
            {
                "body_q_measured": self._body,
                "left_hand_q": self._left,
                "right_hand_q": self._right,
            },
            use_bin_type=True,
        )
        try:
            self._socket.send(self._prefix + payload, flags=zmq.NOBLOCK)
        except zmq.Again:
            return False
        self.published += 1
        return True


class OdomDdsPublisher:
    """Write each UDP odometry sample as rt/odommodestate."""

    def __init__(self, domain: int, interface: str):
        if interface:
            ChannelFactoryInitialize(domain, interface)
        else:
            ChannelFactoryInitialize(domain)
        self._publisher = ChannelPublisher(TOPIC_ODOM, SportModeState_)
        self._publisher.Init()
        self.writes = 0

    def write(self, message) -> None:
        if self._publisher.Write(_sport_sample(message)):
            self.writes += 1

    def close(self) -> None:
        self._publisher.Close()


def _port_open(host: str, port: int, timeout: float = 0.2) -> bool:
    """Return whether a TCP listener is accepting connections."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((host, port))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def _numel(shape: Sequence[int]) -> int:
    count = 1
    for dim in shape:
        count *= int(dim)
    return count if shape else 1


def _finite_floats(dtype: str, chunk: bytes, little: bool) -> Optional[List[float]]:
    endian = "<" if little else ">"
    if dtype == "f32":
        width = 4
        code = "f"
    elif dtype == "f64":
        width = 8
        code = "d"
    else:
        return None
    if len(chunk) % width != 0:
        return None
    count = len(chunk) // width
    values = struct.unpack(endian + code * count, chunk)
    if not all(math.isfinite(value) for value in values):
        return None
    return [float(value) for value in values]


def _packed_fields(raw: bytes, topic: bytes):
    """Return (header, name -> (dtype, shape, bytes)) for one 1440-byte frame."""
    if not raw.startswith(topic):
        return None
    body = raw[len(topic) :]
    if len(body) < HEADER_SIZE:
        return None
    header_raw = body[:HEADER_SIZE].split(b"\x00", 1)[0]
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(header, dict):
        return None
    payload = body[HEADER_SIZE:]
    fields = header.get("fields")
    if not isinstance(fields, list):
        return None
    decoded = {}
    offset = 0
    for field in fields:
        if not isinstance(field, dict):
            return None
        name = field.get("name")
        dtype = field.get("dtype")
        shape = field.get("shape") or []
        if not isinstance(name, str) or dtype not in _PACKED_WIDTH or not isinstance(shape, list):
            return None
        try:
            count = _numel(shape)
        except (TypeError, ValueError):
            return None
        size = count * _PACKED_WIDTH[dtype]
        if offset + size > len(payload):
            return None
        decoded[name] = (dtype, shape, payload[offset : offset + size])
        offset += size
    return header, decoded


def classify_action(raw: bytes) -> Optional[str]:
    """Return which counter a frame increments, or None to drop it.

    Command frames pass through. A pose frame must be protocol v4 with a finite
    64-float token. Joint arrays in the same frame are forwarded with it.
    """
    if raw.startswith(COMMAND_TOPIC):
        return "command"
    if not raw.startswith(POSE_TOPIC):
        return None
    unpacked = _packed_fields(raw, POSE_TOPIC)
    if unpacked is None:
        return None
    header, fields = unpacked
    try:
        version = int(header.get("v", header.get("version", 0)))
    except (TypeError, ValueError):
        return None
    if version != 4:
        return None
    token = fields.get("token_state")
    if token is None:
        return None
    little = header.get("endian", "le") != "be"
    dtype, shape, chunk = token
    try:
        token_count = _numel(shape)
    except (TypeError, ValueError):
        return None
    if token_count != TOKEN_DIM:
        return None
    values = _finite_floats(dtype, chunk, little)
    if values is None or len(values) != TOKEN_DIM:
        return None
    return "token"


class ActionForwarder:
    """Subscribe to Psi0 and publish each accepted frame to the G1."""

    def __init__(self, pose_host: str, pose_port: int, target: str, port: int):
        self.dropped = 0
        self._sent = {kind: 0 for kind in ACTION_KINDS}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pose_host = pose_host
        self._pose_port = pose_port
        self._target = target
        self._port = port
        self._context = zmq.Context()
        self._pub = None
        self._pose = None
        self._last_drop_log = 0.0
        self._thread = threading.Thread(target=self._loop, name="action-zmq-forward", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._sent)

    def _open_sub(self, host: str, port: int):
        sock = self._context.socket(zmq.SUB)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVHWM, 10)
        # The publisher puts the topic in the same frame as the payload.
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.connect(f"tcp://{host}:{port}")
        return sock

    def _open_pub(self):
        pub = self._context.socket(zmq.PUB)
        pub.setsockopt(zmq.LINGER, 0)
        pub.setsockopt(zmq.SNDHWM, 10)
        pub.connect(f"tcp://{self._target}:{self._port}")
        self._pub = pub

    def _wait_port(self, host: str, port: int) -> bool:
        while not self._stop.is_set() and not _port_open(host, port):
            self._stop.wait(0.2)
        return not self._stop.is_set()

    def _loop(self) -> None:
        print(
            f"[UDP RX] waiting for pose tcp://{self._pose_host}:{self._pose_port}",
            flush=True,
        )
        if not self._wait_port(self._pose_host, self._pose_port):
            return
        self._open_pub()
        self._pose = self._open_sub(self._pose_host, self._pose_port)
        poller = zmq.Poller()
        poller.register(self._pose, zmq.POLLIN)
        print(
            f"[UDP RX] pose tcp://{self._pose_host}:{self._pose_port} "
            f"-> tcp://{self._target}:{self._port}",
            flush=True,
        )
        while not self._stop.is_set():
            try:
                events = dict(poller.poll(200))
            except zmq.ZMQError:
                break
            if self._pose in events:
                self._take(self._pose)

    def _take(self, sock) -> None:
        try:
            raw = sock.recv(zmq.NOBLOCK)
        except zmq.Again:
            return
        except zmq.ZMQError:
            return
        kind = classify_action(raw)
        if kind is None:
            self._drop(len(raw))
            return
        try:
            self._pub.send(raw, flags=zmq.NOBLOCK)
        except zmq.Again:
            self.dropped += 1
            return
        except zmq.ZMQError:
            self.dropped += 1
            return
        with self._lock:
            self._sent[kind] += 1

    def _drop(self, size: int) -> None:
        self.dropped += 1
        now = time.monotonic()
        if now - self._last_drop_log < 1.0:
            return
        self._last_drop_log = now
        print(f"[UDP RX] dropped {size}-byte action frame", flush=True)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        for sock in (self._pose, self._pub):
            if sock is not None:
                sock.close(linger=0)
        self._context.term()


def main() -> None:
    parser = argparse.ArgumentParser(description="Receive per-topic G1 state UDP")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--udp-port", type=int, default=5562)
    parser.add_argument("--zmq-port", type=int, default=5557)
    parser.add_argument("--zmq-topic", default="g1_debug")
    parser.add_argument("--dds-domain", type=int, default=0)
    parser.add_argument(
        "--dds-interface",
        default="",
        help="CycloneDDS network interface. Empty matches the Psi0 client's automatic choice.",
    )
    parser.add_argument("--pose-host", default="127.0.0.1")
    parser.add_argument("--pose-port", type=int, default=5556)
    parser.add_argument(
        "--action-target",
        default="192.168.31.115",
        help="G1 address for pose and command frames. Empty disables forwarding.",
    )
    parser.add_argument("--action-port", type=int, default=5571)
    args = parser.parse_args()
    receiver = UdpStateReceiver(args.bind, args.udp_port)
    debug = G1DebugPublisher(args.zmq_port, args.zmq_topic)
    try:
        odom = OdomDdsPublisher(args.dds_domain, args.dds_interface.strip())
    except Exception as exc:
        odom = None
        print(f"[UDP RX] DDS publisher failed: {exc}", flush=True)
    interface = args.dds_interface.strip() or "auto"
    action_target = args.action_target.strip()
    forwarder = None
    if action_target:
        forwarder = ActionForwarder(
            args.pose_host,
            args.pose_port,
            action_target,
            args.action_port,
        )
        forwarder.start()
    print(
        f"[UDP RX] listening on {args.bind}:{args.udp_port}; "
        f"g1_debug tcp://*:{args.zmq_port} topic={args.zmq_topic}; "
        f"DDS {TOPIC_ODOM} domain={args.dds_domain} interface={interface}",
        flush=True,
    )
    if forwarder is not None:
        print(
            f"[UDP RX] action tcp://{args.pose_host}:{args.pose_port} "
            f"-> tcp://{action_target}:{args.action_port}",
            flush=True,
        )
    last = time.time()
    previous = dict(receiver.counts)
    previous_debug = 0
    previous_odom = 0
    previous_action = {kind: 0 for kind in ACTION_KINDS}
    try:
        while True:
            received = receiver.recv(timeout=0.5)
            if received is not None:
                topic, _sequence, message = received
                if topic == TOPIC_ODOM and odom is not None:
                    odom.write(message)
                else:
                    debug.update(topic, message)
            now = time.time()
            if now - last >= 1.0:
                dt = now - last
                rates = []
                for topic in UDP_TOPICS:
                    total = receiver.counts.get(topic, 0)
                    rates.append(f"{topic} {(total - previous.get(topic, 0)) / dt:.0f}Hz")
                debug_hz = (debug.published - previous_debug) / dt
                odom_writes = 0 if odom is None else odom.writes
                odom_hz = (odom_writes - previous_odom) / dt
                rates.append(f"g1_debug {debug_hz:.0f}Hz")
                rates.append(f"dds {odom_hz:.0f}Hz")
                action_sent = (
                    {kind: 0 for kind in ACTION_KINDS}
                    if forwarder is None
                    else forwarder.counts()
                )
                for kind in ACTION_KINDS:
                    delta = action_sent[kind] - previous_action.get(kind, 0)
                    rates.append(f"{kind} {delta / dt:.0f}Hz")
                print("[UDP RX] " + ", ".join(rates))
                previous = dict(receiver.counts)
                previous_debug = debug.published
                previous_odom = odom_writes
                previous_action = action_sent
                last = now
    except KeyboardInterrupt:
        print("\n[UDP RX] stopped")
    finally:
        if forwarder is not None:
            forwarder.close()
        if odom is not None:
            odom.close()
        debug.close()
        receiver.close()


if __name__ == "__main__":
    sys.exit(main() or 0)
