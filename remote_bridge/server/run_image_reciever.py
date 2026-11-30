#!/usr/bin/env python3
"""Receive RealSense frames from the G1 and publish the camera ZMQ schema.

Bind UDP first, then send {"cmd":"start"} on TCP. The G1 returns EH2C
fragments to that TCP peer. Color becomes ego_view; a same-sequence depth
PNG is ego_view_depth. The TCP connection stays open, and a drop starts
the stream again.

The original color JPEG is also served on a ZMQ REP socket. Psi0's client
asks for one frame and expects three parts: that BGR JPEG, a black infrared
JPEG, and a zero uint16 depth image.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import signal
import socket
import struct
import threading
import time
from typing import Optional

import cv2
import numpy as np
import zmq

from gear_sonic.camera.sensor_server import (
    CameraMountPosition,
    ImageMessageSchema,
    SensorServer,
)


def _jpeg(image_bgr: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return buf.tobytes()


BLACK_COLOR_JPEG = _jpeg(np.zeros((480, 640, 3), dtype=np.uint8), 80)
DUMMY_IR_JPEG = _jpeg(np.zeros((8, 8, 3), dtype=np.uint8), 50)
FAKE_DEPTH = np.zeros((480, 640), dtype=np.uint16).tobytes()

HEADER = struct.Struct("!4sBBIHHQ")
MAGIC = b"EH2C"
PROTOCOL_VERSION = 1
STREAM_COLOR = 0
STREAM_DEPTH = 1
START_REPLY_TIMEOUT_S = 20.0
RECONNECT_DELAY_S = 1.0


def _newer(left: int, right: int) -> bool:
    """Return whether uint32 ``left`` is after ``right``."""
    return ((left - right) & 0xFFFFFFFF) < 0x80000000 and left != right


@dataclass
class PublishedFrame:
    sequence: int
    camera_sequence: int
    color: np.ndarray
    color_jpeg: bytes
    depth: Optional[bytes]
    captured_at: float
    captured_monotonic: float


class LatestFrameBuffer:
    """Thread-safe single-frame buffer. A later depth can update the same color."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: Optional[PublishedFrame] = None
        self._sequence = 0
        self._pending_depth: Optional[tuple[int, bytes]] = None

    def store_color(
        self,
        color: np.ndarray,
        color_jpeg: bytes,
        camera_sequence: int,
        captured_at: float,
        captured_monotonic: float,
    ) -> None:
        with self._lock:
            if self._latest is not None and not _newer(
                camera_sequence, self._latest.camera_sequence
            ):
                return
            if (
                self._pending_depth is not None
                and self._pending_depth[0] != camera_sequence
                and not _newer(self._pending_depth[0], camera_sequence)
            ):
                self._pending_depth = None
            depth = None
            if self._pending_depth is not None and self._pending_depth[0] == camera_sequence:
                depth = self._pending_depth[1]
            self._sequence += 1
            self._latest = PublishedFrame(
                sequence=self._sequence,
                camera_sequence=camera_sequence,
                color=color,
                color_jpeg=color_jpeg,
                depth=depth,
                captured_at=captured_at,
                captured_monotonic=captured_monotonic,
            )

    def store_depth(self, png: bytes, camera_sequence: int) -> None:
        with self._lock:
            if (
                self._pending_depth is not None
                and self._pending_depth[0] != camera_sequence
                and not _newer(camera_sequence, self._pending_depth[0])
            ):
                return
            self._pending_depth = (camera_sequence, png)
            if (
                self._latest is None
                or self._latest.camera_sequence != camera_sequence
                or self._latest.depth is not None
            ):
                return
            self._sequence += 1
            self._latest = PublishedFrame(
                sequence=self._sequence,
                camera_sequence=camera_sequence,
                color=self._latest.color,
                color_jpeg=self._latest.color_jpeg,
                depth=png,
                captured_at=self._latest.captured_at,
                captured_monotonic=self._latest.captured_monotonic,
            )

    def latest_color_jpeg(self) -> Optional[bytes]:
        with self._lock:
            if self._latest is None:
                return None
            return self._latest.color_jpeg

    def snapshot(self, after_sequence: int = 0) -> Optional[PublishedFrame]:
        with self._lock:
            if self._latest is None or self._latest.sequence <= after_sequence:
                return None
            return self._latest


class FragmentAssembler:
    """Collect EH2C pieces. A newer sequence discards an unfinished frame."""

    def __init__(self) -> None:
        self._latest: dict[int, int] = {}
        self._partial: dict[int, dict] = {}

    def push(self, packet: bytes):
        if len(packet) < HEADER.size:
            return None
        magic, version, stream, sequence, index, count, timestamp_ns = HEADER.unpack_from(packet)
        if (
            magic != MAGIC
            or version != PROTOCOL_VERSION
            or count == 0
            or index >= count
        ):
            return None
        seen = self._latest.get(stream)
        if seen is not None and sequence != seen and not _newer(sequence, seen):
            return None
        if seen != sequence:
            self._partial.pop(stream, None)
            self._latest[stream] = sequence
        slot = self._partial.get(stream)
        if slot is None or slot["sequence"] != sequence:
            slot = {
                "sequence": sequence,
                "count": count,
                "timestamp_ns": timestamp_ns,
                "parts": {},
            }
            self._partial[stream] = slot
        if slot["count"] != count:
            return None
        slot["parts"][index] = packet[HEADER.size:]
        if len(slot["parts"]) != count:
            return None
        payload = b"".join(slot["parts"][i] for i in range(count))
        self._partial.pop(stream, None)
        return stream, sequence, timestamp_ns, payload


def build_camera_payload(
    color: np.ndarray,
    captured_at: float,
    received_at: float,
    depth_png: Optional[bytes] = None,
) -> dict:
    """Publish RGB ego_view and, when present, the original depth PNG bytes."""
    ego = CameraMountPosition.EGO_VIEW.value
    timestamps = {ego: captured_at, f"{ego}_received": received_at}
    images = {ego: color}
    if depth_png is not None:
        images[f"{ego}_depth"] = depth_png
        timestamps[f"{ego}_depth"] = captured_at
    return ImageMessageSchema(timestamps=timestamps, images=images).serialize()


def _read_line(sock: socket.socket, stop_event: threading.Event, timeout_s: float) -> Optional[str]:
    deadline = time.monotonic() + timeout_s
    sock.settimeout(0.5)
    data = bytearray()
    while b"\n" not in data:
        if stop_event.is_set() or time.monotonic() >= deadline:
            return None
        try:
            piece = sock.recv(256)
        except socket.timeout:
            continue
        except OSError:
            return None
        if not piece:
            return None
        data.extend(piece)
        if len(data) > 4096:
            return None
    return data.split(b"\n", 1)[0].decode("utf-8")


class RealSenseReceiver:
    """UDP reassembly plus the TCP control connection that keeps the G1 sending."""

    def __init__(self, args: argparse.Namespace, frames: LatestFrameBuffer, shutdown: threading.Event) -> None:
        self.args = args
        self.frames = frames
        self.shutdown = shutdown
        self.assembler = FragmentAssembler()
        self.complete_frames = 0
        self.reconnects = 0
        self._robot_ip = socket.getaddrinfo(
            args.robot_host, args.control_port, socket.AF_INET, socket.SOCK_STREAM
        )[0][4][0]
        self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._udp.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self._udp.bind(("0.0.0.0", args.udp_port))
        self._udp.settimeout(0.5)
        self._receive_thread = threading.Thread(target=self._receive_loop, name="realsense-udp", daemon=True)
        self._control_thread = threading.Thread(target=self._control_loop, name="realsense-control", daemon=True)

    def start(self) -> None:
        self._receive_thread.start()
        self._control_thread.start()

    def stop(self) -> None:
        self.shutdown.set()
        try:
            self._udp.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._receive_thread.join(timeout=2.0)
        self._control_thread.join(timeout=START_REPLY_TIMEOUT_S + 2.0)
        self._udp.close()

    def _receive_loop(self) -> None:
        while not self.shutdown.is_set():
            try:
                packet, addr = self._udp.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            if addr[0] != self._robot_ip:
                continue
            assembled = self.assembler.push(packet)
            if assembled is None:
                continue
            stream, sequence, timestamp_ns, payload = assembled
            if stream == STREAM_COLOR:
                bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                self.frames.store_color(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                    payload,
                    sequence,
                    timestamp_ns / 1e9,
                    time.monotonic(),
                )
                self.complete_frames += 1
            elif stream == STREAM_DEPTH and payload:
                self.frames.store_depth(payload, sequence)

    def _control_loop(self) -> None:
        while not self.shutdown.is_set():
            try:
                sock = socket.create_connection(
                    (self._robot_ip, self.args.control_port), timeout=2.0
                )
            except OSError as exc:
                print(f"[RealSense] control connect failed: {exc}; retrying", flush=True)
                self.reconnects += 1
                self.shutdown.wait(RECONNECT_DELAY_S)
                continue
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                command = '{"cmd":"start","udp_port":%d}\n' % self.args.udp_port
                sock.sendall(command.encode("ascii"))
                line = _read_line(sock, self.shutdown, START_REPLY_TIMEOUT_S)
                if line is None:
                    if not self.shutdown.is_set():
                        print("[RealSense] start produced no reply; reconnecting", flush=True)
                else:
                    self._hold_stream(sock, line)
            finally:
                sock.close()
            if not self.shutdown.is_set():
                self.reconnects += 1
                self.shutdown.wait(RECONNECT_DELAY_S)

    def _hold_stream(self, sock: socket.socket, line: str) -> None:
        try:
            reply = json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"[RealSense] invalid start reply: {exc}", flush=True)
            self.shutdown.set()
            return
        if not reply.get("ok"):
            print(f"[RealSense] start refused: {reply.get('error', line)}", flush=True)
            self.shutdown.set()
            return
        print(
            f"[RealSense] streaming from {self._robot_ip}:{self.args.control_port} "
            f"to UDP :{self.args.udp_port}",
            flush=True,
        )
        sock.settimeout(0.5)
        while not self.shutdown.is_set():
            try:
                piece = sock.recv(1)
            except socket.timeout:
                continue
            except OSError:
                piece = b""
            if not piece:
                print("[RealSense] control connection closed; reconnecting", flush=True)
                break
        if self.shutdown.is_set():
            try:
                sock.sendall(b'{"cmd":"stop"}\n')
            except OSError:
                pass


class PsiCameraRep:
    """Answer Psi0 camera requests with the latest BGR JPEG and two placeholders."""

    def __init__(
        self,
        frames: LatestFrameBuffer,
        bind: str,
        port: int,
        shutdown: threading.Event,
    ) -> None:
        self.frames = frames
        self.shutdown = shutdown
        self.replies = 0
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REP)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.bind(f"tcp://{bind}:{port}")
        self._thread = threading.Thread(target=self._loop, name="psi-camera-rep", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.shutdown.set()
        self._thread.join(timeout=2.0)
        self._socket.close(linger=0)
        self._context.term()

    def _loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        while not self.shutdown.is_set():
            if self._socket not in dict(poller.poll(50)):
                continue
            try:
                self._socket.recv()
                jpeg = self.frames.latest_color_jpeg() or BLACK_COLOR_JPEG
                self._socket.send_multipart([jpeg, DUMMY_IR_JPEG, FAKE_DEPTH])
            except zmq.ZMQError:
                break
            self.replies += 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RealSense UDP receiver to camera ZMQ relay")
    parser.add_argument("--robot-host", required=True, help="G1 WiFi address")
    parser.add_argument("--control-port", type=int, default=5555)
    parser.add_argument("--udp-port", type=int, default=5556)
    parser.add_argument("--pub-port", type=int, default=5559)
    parser.add_argument("--psi-bind", default="127.0.0.1")
    parser.add_argument("--psi-port", type=int, default=5558)
    parser.add_argument("--fps", type=float, default=30.0, help="Maximum ZMQ publish rate")
    parser.add_argument(
        "--show_ego_view",
        action="store_true",
        help="Open an OpenCV window for the received ego_view color stream",
    )
    args = parser.parse_args()
    for name in ("control_port", "udp_port", "pub_port", "psi_port"):
        port = getattr(args, name)
        if port < 1 or port > 65535:
            parser.error(f"--{name.replace('_', '-')} must be an integer from 1 to 65535")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    return args


def main() -> None:
    args = parse_args()
    frames = LatestFrameBuffer()
    publisher = SensorServer()
    publisher.start_server(args.pub_port)
    shutdown = threading.Event()
    receiver = RealSenseReceiver(args, frames, shutdown)
    psi_rep = PsiCameraRep(frames, args.psi_bind, args.psi_port, shutdown)

    def handle_signal(_signum, _frame) -> None:
        shutdown.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    receiver.start()
    psi_rep.start()
    if args.show_ego_view:
        cv2.namedWindow("ego_view", cv2.WINDOW_NORMAL)
    print(
        f"[RealSense] UDP :{args.udp_port} control=tcp://{args.robot_host}:{args.control_port} "
        f"-> tcp://*:{args.pub_port} at <= {args.fps:g} FPS; "
        f"Psi0 REP tcp://{args.psi_bind}:{args.psi_port}",
        flush=True,
    )
    publish_interval = 1.0 / args.fps
    last_sequence = 0
    published_frames = 0
    last_stats_time = time.monotonic()
    last_stats_frames = 0
    try:
        while not shutdown.is_set():
            loop_start = time.monotonic()
            captured = frames.snapshot(after_sequence=last_sequence)
            if captured is not None:
                publisher.send_message(
                    build_camera_payload(
                        captured.color,
                        captured_at=captured.captured_at,
                        received_at=time.time(),
                        depth_png=captured.depth,
                    )
                )
                last_sequence = captured.sequence
                published_frames += 1
                if args.show_ego_view:
                    cv2.imshow("ego_view", cv2.cvtColor(captured.color, cv2.COLOR_RGB2BGR))

            now = time.monotonic()
            if now - last_stats_time >= 5.0:
                window = now - last_stats_time
                fps = (published_frames - last_stats_frames) / window
                latest = frames.snapshot()
                age = now - latest.captured_monotonic if latest is not None else float("inf")
                print(
                    f"[RealSense] published={published_frames} fps={fps:.1f} "
                    f"complete={receiver.complete_frames} last_frame_age={age:.3f}s "
                    f"reconnects={receiver.reconnects}",
                    flush=True,
                )
                last_stats_time = now
                last_stats_frames = published_frames

            if args.show_ego_view and (cv2.waitKey(1) & 0xFF) == ord("q"):
                shutdown.set()

            remaining = publish_interval - (time.monotonic() - loop_start)
            shutdown.wait(max(0.001, remaining))
    finally:
        receiver.stop()
        psi_rep.stop()
        publisher.stop_server()
        if args.show_ego_view:
            cv2.destroyAllWindows()
        print(f"[RealSense] stopped after publishing {published_frames} frames", flush=True)


if __name__ == "__main__":
    main()
