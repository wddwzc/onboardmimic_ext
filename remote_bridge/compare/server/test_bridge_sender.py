#!/usr/bin/env python3
"""Send planner teleop frames to the G1 relay in bridge.py.

The relay binds tcp://*:5571 and republishes on tcp://127.0.0.1:5556 for
g1_deploy_onnx_ref. This does not use the 5561 lowcmd channel.

  Enter once:  command start=1 stop=0 planner=1, then IDLE planner at 20 Hz
  Enter again: planner mode=2 (WALK), movement and facing forward, speed=1 m/s

Run bridge.py on the G1 before starting this. The second Enter commands a
real deploy process to walk forward. 1 m/s is inside WALK (mode=2, 0.8–2.5 m/s).

  .venv_teleop/bin/python compare/bridge/server/test_bridge_sender.py
  .venv_teleop/bin/python compare/bridge/server/test_bridge_sender.py --host 192.168.0.233
"""

from __future__ import annotations

import argparse
import json
import os
import select
import struct
import sys
import time

import zmq

from packed_wifi import HEADER_IN, HEADER_OUT, shrink_packed_header

_RATE_HZ = 20.0
_COMMAND_BURST_S = 0.5


def _pack(topic: str, fields: list, payload: bytes) -> bytes:
    header = {"v": 1, "endian": "le", "count": 1, "fields": fields}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(raw) > HEADER_IN:
        raise RuntimeError(f"{topic} header is {len(raw)} bytes")
    return topic.encode("ascii") + raw.ljust(HEADER_IN, b"\x00") + payload


def _planner(mode: int, movement: tuple[float, float, float], speed: float) -> bytes:
    frame = _pack(
        "planner",
        [
            {"name": "mode", "dtype": "i32", "shape": [1]},
            {"name": "movement", "dtype": "f32", "shape": [3]},
            {"name": "facing", "dtype": "f32", "shape": [3]},
            {"name": "speed", "dtype": "f32", "shape": [1]},
            {"name": "height", "dtype": "f32", "shape": [1]},
        ],
        struct.pack(
            "<i3f3fff",
            mode,
            movement[0],
            movement[1],
            movement[2],
            1.0,
            0.0,
            0.0,
            speed,
            -1.0,
        ),
    )
    shrunk = shrink_packed_header(frame)
    if shrunk is None:
        raise RuntimeError("planner frame does not fit in a 1280-byte header")
    return shrunk


def fixed_frames() -> tuple[bytes, bytes, bytes]:
    """Return the enter command, the IDLE planner frame, and the 1 m/s WALK frame."""
    command = _pack(
        "command",
        [
            {"name": "start", "dtype": "u8", "shape": [1]},
            {"name": "stop", "dtype": "u8", "shape": [1]},
            {"name": "planner", "dtype": "u8", "shape": [1]},
        ],
        struct.pack("BBB", 1, 0, 1),
    )
    shrunk_command = shrink_packed_header(command)
    if shrunk_command is None:
        raise RuntimeError("command frame does not fit in a 1280-byte header")
    idle = _planner(0, (0.0, 0.0, 0.0), -1.0)
    walk = _planner(2, (1.0, 0.0, 0.0), 1.0)
    return shrunk_command, idle, walk


def _enter_pressed() -> bool:
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if not ready:
        return False
    sys.stdin.readline()
    return True


def _describe(frame: bytes, topic: str) -> str:
    body = frame[len(topic) :]
    header = json.loads(body[:HEADER_OUT].split(b"\x00", 1)[0])
    names = [field["name"] for field in header["fields"]]
    return f"{topic} {len(frame)} bytes fields={names}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send fixed teleop control frames to bridge.py")
    parser.add_argument(
        "--host",
        default=os.environ.get("EGH_G1_HOST", "192.168.0.233"),
        help="G1 address (default EGH_G1_HOST or 192.168.0.233)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("EGH_G1_TELEOP_PORT", "5571")),
        help="bridge.py teleop ingress (default 5571)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command, idle, walk = fixed_frames()
    print(_describe(command, "command"))
    print("  start=1 stop=0 planner=1")
    print(_describe(idle, "planner"))
    print("  hold: mode=0 movement=0,0,0 facing=1,0,0 speed=-1 height=-1")
    print(_describe(walk, "planner"))
    print("  walk: mode=2 movement=1,0,0 facing=1,0,0 speed=1 height=-1")
    endpoint = f"tcp://{args.host}:{args.port}"
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.SNDHWM, 20)
    socket.connect(endpoint)
    print(f"[test_bridge_sender] PUB connect {endpoint}.")
    print("[test_bridge_sender] Enter: start planner control and hold still.")
    print("[test_bridge_sender] Enter again: walk forward at 1 m/s. Ctrl-C to stop.")
    time.sleep(0.5)
    period = 1.0 / _RATE_HZ
    phase = "wait"
    command_until = 0.0
    sent = 0
    sent_at_report = 0
    last_report = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if _enter_pressed():
                if phase == "wait":
                    phase = "hold"
                    command_until = now + _COMMAND_BURST_S
                    sent = 0
                    sent_at_report = 0
                    last_report = now
                    print("[test_bridge_sender] control on, holding IDLE")
                elif phase == "hold":
                    phase = "walk"
                    sent = 0
                    sent_at_report = 0
                    last_report = now
                    print("[test_bridge_sender] walking forward at 1 m/s")
            if phase == "hold":
                if now < command_until:
                    socket.send(command)
                socket.send(idle)
                sent += 1
            elif phase == "walk":
                socket.send(walk)
                sent += 1
            elapsed = now - last_report
            if phase != "wait" and elapsed >= 1.0:
                label = "IDLE" if phase == "hold" else "WALK 1 m/s"
                hz = (sent - sent_at_report) / elapsed
                print(
                    f"[test_bridge_sender] {label}: {sent} planner frames, {hz:.1f} Hz"
                )
                sent_at_report = sent
                last_report = now
            time.sleep(period)
    except KeyboardInterrupt:
        print(f"\n[test_bridge_sender] stopped in {phase} after {sent} planner frames")
    finally:
        socket.close(linger=0)
        context.term()


if __name__ == "__main__":
    main()
