"""Intel RealSense capture for the standalone ego-view relay.

The camera stays on the G1. A host opens a TCP connection to start or stop
capture. JPEG and PNG bytes then leave as UDP datagrams addressed to that
TCP peer. Nothing is sent until a start command is active.

TCP control is one JSON object per line, on port 5555 by default:

    {"cmd":"start","udp_port":5556}
    {"cmd":"stop"}

``udp_port`` defaults to 5556. Replies are ``{"ok":true}`` or
``{"ok":false,"error":"..."}``. One control connection is served at a time;
a new connection replaces the previous one and stops its stream.

Each UDP datagram is at most 1400 bytes so it does not rely on IP
fragmentation. The header is network byte order::

    magic           4s   b"EH2C"
    version         u8   1
    stream          u8   0 color JPEG, 1 depth PNG
    sequence        u32  frame number shared by color and depth
    fragment_index  u16  zero-based index
    fragment_count  u16  number of datagrams for this stream and frame
    timestamp_ns    u64  capture time

The payload is the remaining bytes. Concatenate fragments 0 .. count-1 for
the same sequence and stream. The capture buffer keeps only the newest
frame, so a slow sender skips frames it did not finish.
"""

from __future__ import annotations

import argparse
import json
import signal
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass
from typing import Iterator, Optional

COLOR_SIZE = (640, 480)
DEPTH_SIZE = (640, 480)
FPS = 30
JPEG_QUALITY = 80
DESCRIPTION = "RealSense ego view, 640x480 color JPEG and depth PNG"
DEFAULT_PORT = 5555
DEFAULT_UDP_PORT = 5556
# Librealsense can spend well over 10s failing before the V4L fallback opens.
START_TIMEOUT_S = 30.0
MAX_DATAGRAM = 1400
MAGIC = b"EH2C"
PROTOCOL_VERSION = 1
STREAM_COLOR = 0
STREAM_DEPTH = 1
HEADER = struct.Struct("!4sBBIHHQ")
MAX_PAYLOAD = MAX_DATAGRAM - HEADER.size
_SUPERSEDED = object()


@dataclass(frozen=True)
class CapturedFrame:
    sequence: int
    timestamp_ns: int
    color: Optional[bytes]
    depth: Optional[bytes]


def _encode_bgr(image) -> bytes:
    import cv2

    ok, encoded = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return encoded.tobytes()


def _encode_color(image) -> bytes:
    import cv2

    return _encode_bgr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def _encode_depth(image) -> bytes:
    import cv2

    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return encoded.tobytes()


def iter_datagrams(
    stream_id: int,
    sequence: int,
    timestamp_ns: int,
    payload: bytes,
) -> Iterator[bytes]:
    """Split one encoded image into UDP datagrams of at most 1400 bytes."""
    if not payload:
        return
    count = (len(payload) + MAX_PAYLOAD - 1) // MAX_PAYLOAD
    if count > 0xFFFF:
        raise RuntimeError("frame exceeds UDP fragment limit")
    for index in range(count):
        chunk = payload[index * MAX_PAYLOAD : (index + 1) * MAX_PAYLOAD]
        yield HEADER.pack(
            MAGIC,
            PROTOCOL_VERSION,
            stream_id,
            sequence & 0xFFFFFFFF,
            index,
            count,
            timestamp_ns & 0xFFFFFFFFFFFFFFFF,
        ) + chunk


def parse_command(line: str):
    """Return ``("noop", None)``, ``("stop", None)``, or ``("start", udp_port)``."""
    text = line.strip()
    if not text:
        return "noop", None
    try:
        message = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid JSON: {}".format(exc.msg)) from exc
    if not isinstance(message, dict):
        raise ValueError("command must be a JSON object")
    command = message.get("cmd")
    if command == "stop":
        return "stop", None
    if command != "start":
        raise ValueError("cmd must be start or stop")
    if "udp_port" not in message:
        return "start", DEFAULT_UDP_PORT
    port = message["udp_port"]
    if isinstance(port, bool) or not isinstance(port, int):
        raise ValueError("udp_port must be an integer")
    if port < 1 or port > 65535:
        raise ValueError("udp_port must be an integer from 1 to 65535")
    return "start", port


class RealSenseCapture:
    """Background RealSense reader. Only the newest finished frame is kept."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Optional[CapturedFrame] = None
        self._sequence = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.status = "starting"

    def start(self) -> bool:
        self._thread = threading.Thread(target=self._run, name="realsense", daemon=True)
        self._thread.start()
        return True

    def take(self) -> Optional[CapturedFrame]:
        with self._lock:
            return self._frame

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _publish_local(self, color: Optional[bytes], depth: Optional[bytes]) -> None:
        if not color and not depth:
            return
        timestamp_ns = time.time_ns()
        with self._lock:
            self._sequence += 1
            self._frame = CapturedFrame(self._sequence, timestamp_ns, color, depth)

    def _run(self) -> None:
        try:
            self._run_v4l()
            return
        except Exception as exc:
            if self._stop.is_set():
                return
            print(f"[RealSense] V4L unavailable ({exc}); using SDK")
        self._run_sdk()

    def _run_sdk(self) -> None:
        import numpy as np
        import pyrealsense2 as rs

        pipeline = rs.pipeline()
        config = rs.config()
        try:
            config.enable_stream(
                rs.stream.color, COLOR_SIZE[0], COLOR_SIZE[1], rs.format.rgb8, FPS
            )
            config.enable_stream(
                rs.stream.depth, DEPTH_SIZE[0], DEPTH_SIZE[1], rs.format.z16, FPS
            )
            profile = pipeline.start(config)
            device = profile.get_device()
            name = device.get_info(rs.camera_info.name)
            serial = device.get_info(rs.camera_info.serial_number)
            self.status = "streaming"
            print(f"[RealSense] {name} serial {serial} capture ready")
            while not self._stop.is_set():
                try:
                    frames = pipeline.wait_for_frames(timeout_ms=1000)
                except RuntimeError:
                    continue
                color = frames.get_color_frame()
                depth = frames.get_depth_frame()
                if not color or not depth:
                    continue
                color_image = np.asanyarray(color.get_data())
                depth_image = np.asanyarray(depth.get_data())
                if color_image.size == 0 or depth_image.size == 0:
                    continue
                self._publish_local(_encode_color(color_image), _encode_depth(depth_image))
        except Exception as exc:
            self.status = f"not streaming: {exc}"
            print(f"[RealSense] capture stopped: {exc}")
        finally:
            if self.status == "streaming":
                try:
                    pipeline.stop()
                except Exception:
                    pass

    def _color_device(self) -> str:
        import os

        import cv2

        root = "/sys/class/video4linux"
        for name in sorted(os.listdir(root)):
            iface_path = os.path.join(root, name, "device", "interface")
            try:
                with open(iface_path, "r", encoding="utf-8") as handle:
                    iface = handle.read()
            except OSError:
                continue
            if not iface.strip().endswith("RGB"):
                continue
            device = "/dev/" + name
            capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
            opened = capture.isOpened()
            capture.release()
            if opened:
                return device
        raise RuntimeError("RealSense RGB video node not found")

    def _run_v4l(self) -> None:
        import cv2

        device = self._color_device()
        capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
        try:
            if not capture.isOpened():
                raise RuntimeError(f"cannot open {device}")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, COLOR_SIZE[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, COLOR_SIZE[1])
            capture.set(cv2.CAP_PROP_FPS, FPS)
            self.status = "streaming color via V4L; depth unavailable"
            print(f"[RealSense] color {device} capture ready")
            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok or frame is None or frame.size == 0:
                    continue
                self._publish_local(_encode_bgr(frame), None)
        except Exception as exc:
            if self.status.startswith("streaming"):
                self.status = f"not streaming: {exc}"
                print(f"[RealSense] capture stopped: {exc}")
                return
            raise
        finally:
            capture.release()


def _read_line(conn: socket.socket) -> Optional[str]:
    data = bytearray()
    while True:
        try:
            piece = conn.recv(1)
        except OSError:
            return None
        if not piece:
            return None
        if piece == b"\n":
            return data.decode("utf-8").strip("\r")
        data.extend(piece)
        if len(data) > 4096:
            raise ValueError("command line too long")


def _reply(conn: socket.socket, ok: bool, error: Optional[str] = None) -> None:
    body = {"ok": bool(ok)}
    if error:
        body["error"] = str(error)
    payload = json.dumps(body, ensure_ascii=True, separators=(",", ":")) + "\n"
    try:
        conn.sendall(payload.encode("ascii"))
    except OSError:
        pass


class RealSenseRelay:
    """TCP start/stop control with UDP image delivery to the control peer."""

    def __init__(self, port: int) -> None:
        self._port = int(port)
        self.bound_port = 0
        self.ready = threading.Event()
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._generation = 0
        self._client: Optional[socket.socket] = None
        self._capture: Optional[RealSenseCapture] = None
        self._target: Optional[tuple] = None
        self._listen: Optional[socket.socket] = None
        self._udp: Optional[socket.socket] = None
        self._send_thread: Optional[threading.Thread] = None

    def stop(self) -> None:
        self._stopped.set()
        listen = self._listen
        if listen is not None:
            try:
                listen.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        with self._lock:
            client = self._client
        if client is not None:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def run(self) -> int:
        listen = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listen.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listen.bind(("0.0.0.0", self._port))
            listen.listen(1)
            listen.settimeout(0.5)
        except OSError as exc:
            listen.close()
            print(f"[RealSense] cannot bind TCP control port {self._port}: {exc}", file=sys.stderr)
            return 1
        self._listen = listen
        self.bound_port = listen.getsockname()[1]
        self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        self._send_thread = threading.Thread(target=self._send_loop, name="realsense-udp", daemon=True)
        self._send_thread.start()
        self.ready.set()
        print(f"[RealSense] TCP control on 0.0.0.0:{self.bound_port} ({DESCRIPTION})")
        try:
            while not self._stopped.is_set():
                try:
                    conn, addr = listen.accept()
                except socket.timeout:
                    continue
                except OSError:
                    if self._stopped.is_set():
                        break
                    raise
                self._accept(conn, addr)
        finally:
            self._stopped.set()
            self._stop_stream()
            if self._send_thread is not None:
                self._send_thread.join(timeout=2.0)
            if self._udp is not None:
                self._udp.close()
            listen.close()
        return 0

    def _accept(self, conn: socket.socket, addr: tuple) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with self._lock:
            previous = self._client
            self._generation += 1
            generation = self._generation
            self._client = conn
        if previous is not None:
            try:
                previous.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            previous.close()
        self._stop_stream()
        print(f"[RealSense] control connection from {addr[0]}:{addr[1]}")
        threading.Thread(
            target=self._serve_client,
            args=(conn, addr, generation),
            name="realsense-control",
            daemon=True,
        ).start()

    def _serve_client(self, conn: socket.socket, addr: tuple, generation: int) -> None:
        current = False
        try:
            while not self._stopped.is_set():
                with self._lock:
                    if self._generation != generation:
                        return
                try:
                    line = _read_line(conn)
                except ValueError as exc:
                    _reply(conn, False, str(exc))
                    return
                if line is None:
                    return
                with self._lock:
                    if self._generation != generation:
                        return
                if not self._dispatch(line, conn, addr, generation):
                    return
        finally:
            with self._lock:
                current = self._generation == generation
                if current:
                    self._client = None
            try:
                conn.close()
            except OSError:
                pass
            if current:
                self._stop_stream()
                print("[RealSense] control closed; UDP stopped")

    def _dispatch(self, line: str, conn: socket.socket, addr: tuple, generation: int) -> bool:
        try:
            command, udp_port = parse_command(line)
        except ValueError as exc:
            _reply(conn, False, str(exc))
            return True
        if command == "noop":
            return True
        if command == "stop":
            self._stop_stream()
            _reply(conn, True)
            return True
        result = self._begin_stream(generation, addr[0], int(udp_port))
        if result is _SUPERSEDED:
            return False
        if result:
            _reply(conn, False, str(result))
        else:
            _reply(conn, True)
        return True

    def _begin_stream(self, generation: int, host: str, udp_port: int):
        capture = RealSenseCapture()
        capture.start()
        ready = self._wait_until_ready(capture, generation)
        previous = None
        still_current = False
        with self._lock:
            still_current = self._generation == generation and not self._stopped.is_set()
            if still_current and ready:
                previous = self._capture
                self._capture = capture
                self._target = (host, udp_port)
        if not still_current:
            capture.stop()
            return _SUPERSEDED
        if not ready:
            capture.stop()
            if capture.status == "starting":
                return "capture did not start"
            return capture.status
        if previous is not None and previous is not capture:
            previous.stop()
        print(f"[RealSense] UDP target {host}:{udp_port} ({capture.status})")
        return None

    def _wait_until_ready(self, capture: RealSenseCapture, generation: int) -> bool:
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._stopped.is_set():
                return False
            with self._lock:
                if self._generation != generation:
                    return False
            status = capture.status
            if status != "starting":
                return status.startswith("streaming")
            time.sleep(0.05)
        return False

    def _stop_stream(self) -> None:
        with self._lock:
            capture = self._capture
            self._capture = None
            self._target = None
        if capture is not None:
            capture.stop()

    def _snapshot(self):
        with self._lock:
            return self._capture, self._target

    def _send_loop(self) -> None:
        frames = 0
        datagrams = 0
        last_frames = 0
        last_datagrams = 0
        last_stat = time.monotonic()
        last_capture: Optional[RealSenseCapture] = None
        last_sequence = 0
        while not self._stopped.is_set():
            capture, target = self._snapshot()
            sent_frame = False
            if capture is not last_capture:
                last_capture = capture
                last_sequence = 0
            frame = capture.take() if capture is not None and target is not None else None
            if frame is not None and frame.sequence != last_sequence and self._udp is not None:
                pieces = []
                if frame.color:
                    pieces.append((STREAM_COLOR, frame.color))
                if frame.depth:
                    pieces.append((STREAM_DEPTH, frame.depth))
                try:
                    for stream_id, payload in pieces:
                        for packet in iter_datagrams(
                            stream_id, frame.sequence, frame.timestamp_ns, payload
                        ):
                            self._udp.sendto(packet, target)
                            datagrams += 1
                except OSError as exc:
                    print(f"[RealSense] UDP send failed: {exc}")
                    time.sleep(0.05)
                else:
                    last_sequence = frame.sequence
                    if pieces:
                        frames += 1
                        sent_frame = True
            now = time.monotonic()
            if now - last_stat >= 5.0:
                elapsed = now - last_stat
                status = capture.status if capture is not None else "idle"
                target_text = "none" if target is None else f"{target[0]}:{target[1]}"
                print(
                    "[RealSense] tx: {:.0f}Hz, {:.0f} datagrams/s | "
                    "frames={} datagrams={} | target={} | {}".format(
                        (frames - last_frames) / elapsed,
                        (datagrams - last_datagrams) / elapsed,
                        frames,
                        datagrams,
                        target_text,
                        status,
                    )
                )
                last_frames = frames
                last_datagrams = datagrams
                last_stat = now
            if not sent_frame:
                time.sleep(0.001)


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RealSense TCP control and UDP image relay"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"TCP control port (default {DEFAULT_PORT})",
    )
    args = parser.parse_args(argv)
    if args.port <= 0 or args.port > 65535:
        parser.error("--port must be a valid TCP port")
    return args


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    relay = RealSenseRelay(args.port)

    def handle_signal(_signum: int, _frame: object) -> None:
        relay.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    try:
        return relay.run()
    finally:
        print("[RealSense] shutdown complete")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
