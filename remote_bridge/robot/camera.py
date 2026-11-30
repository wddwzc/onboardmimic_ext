"""Ego-view relay for RealSense or a side-by-side stereo camera.

The camera stays on the G1. A host opens a TCP connection to start or stop
capture. Encoded frames then leave as UDP datagrams addressed to that TCP
peer. Nothing is sent until a start command is active.

Choose the camera when the process starts. TCP control is still one JSON
object per line, on port 5555 by default:

    {"cmd":"start","udp_port":5556}
    {"cmd":"stop"}

``udp_port`` defaults to 5556. Replies are ``{"ok":true}`` or
``{"ok":false,"error":"..."}``. One control connection is served at a time;
a new connection replaces the previous one and stops its stream.

Each UDP datagram is at most 1400 bytes so it does not rely on IP
fragmentation. The header is network byte order::

    magic           4s   b"EH2C"
    version         u8   1
    stream          u8   0 color or left JPEG, 1 depth PNG, 2 right JPEG
    sequence        u32  frame number shared by the streams of one capture
    fragment_index  u16  zero-based index
    fragment_count  u16  number of datagrams for this stream and frame
    timestamp_ns    u64  capture time

The payload is the remaining bytes. Concatenate fragments 0 .. count-1 for
the same sequence and stream. The capture buffer keeps only the newest
frame, so a slow sender skips frames it did not finish.

RealSense sends stream 0 as color JPEG and stream 1 as depth PNG. Stereo
sends stream 0 as the left eye and stream 2 as the right eye. Stereo does
not send depth, so an older receiver that treats stream 1 as a depth PNG
still accepts the left eye.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import select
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
CAMERA_STATS_PATH = "/tmp/onboardmimic-camera-relay-stats.json"
JPEG_QUALITY = 80
DEFAULT_PORT = 5555
DEFAULT_UDP_PORT = 5556
# Librealsense can spend well over 10s failing before the V4L fallback opens.
START_TIMEOUT_S = 30.0
MAX_DATAGRAM = 1400
MAGIC = b"EH2C"
PROTOCOL_VERSION = 1
STREAM_COLOR = 0
STREAM_DEPTH = 1
STREAM_RIGHT = 2
HEADER = struct.Struct("!4sBBIHHQ")
MAX_PAYLOAD = MAX_DATAGRAM - HEADER.size
_SUPERSEDED = object()

# crop mode: this sensor has no 2560x960. The next MJPG mode is 2560x720,
# so each eye is 1280x720. CROP_X/Y/W/H are pixels in that eye (both eyes).
# Default window is the centered 4:3 region, then resized to 640x480.
# Shrink CROP_W/CROP_H to zoom in; shift CROP_X/CROP_Y to reframe.
# Set CROP_MODE False to publish the native 640x480 frame.
CROP_MODE = True
CROP_X = 40
CROP_Y = 260
CROP_W = 940
CROP_H = 440
_PUBLISH_W = 640
_PUBLISH_H = 480

STEREO_VENDOR = "1bcf"
STEREO_PRODUCT = "2d4f"
_HIGH_SPEED_MBPS = 480
_MJPG = 0x47504A4D  # V4L2_PIX_FMT_MJPEG
# v4l2_format begins with a 4-byte type. The union is 8-byte aligned, so the
# pixel fields start at byte 8 and the struct is 208 bytes (VIDIOC_S_FMT
# 0xC0D05605). Reading them at byte 4 turns a real 640x480 MJPG result into
# 1280x640 fourcc 0x1e0. The 204-byte request is the older layout with no padding.
_FMT_IOCTLS = (
    (208, 0xC0D05605, 8),
    (204, 0xC0CC5605, 4),
)
_PARM_IOCTL = 0xC0CC5616  # VIDIOC_S_PARM, struct v4l2_streamparm is 204 bytes
_V4L_CAPTURE = 1  # V4L2_BUF_TYPE_VIDEO_CAPTURE
_STEREO_RETRY_S = 0.3


@dataclass(frozen=True)
class CapturedFrame:
    sequence: int
    timestamp_ns: int
    color: Optional[bytes]
    depth: Optional[bytes]
    right: Optional[bytes] = None


class StereoModeUnavailable(RuntimeError):
    """The open device is not delivering the requested capture mode."""


def _description(camera: str) -> str:
    if camera == "stereo_left":
        if CROP_MODE:
            return "Stereo left eye, MJPG 2560x720 left half cropped to 640x480 JPEG"
        return "Stereo left eye, left half of 1280x480 as 640x480 JPEG"
    if camera == "stereo":
        if CROP_MODE:
            return "Stereo ego view, MJPG 2560x720 cropped to 640x480 left and right JPEG"
        return "Stereo ego view, 640x480 left and right JPEG"
    return "RealSense ego view, 640x480 color JPEG and depth PNG"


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


def _crop_resize(image):
    """Crop ``image`` with the hardcoded window and scale it to 640x480.

    The returned window is the rectangle actually used after clamping.
    """
    import cv2

    height, width = image.shape[:2]
    if width < 1 or height < 1:
        resized = cv2.resize(image, (_PUBLISH_W, _PUBLISH_H), interpolation=cv2.INTER_LINEAR)
        return resized, (0, 0, width, height)
    x = min(max(CROP_X, 0), width - 1)
    y = min(max(CROP_Y, 0), height - 1)
    crop_w = min(max(CROP_W, 1), width - x)
    crop_h = min(max(CROP_H, 1), height - y)
    cropped = image[y : y + crop_h, x : x + crop_w]
    if crop_w == _PUBLISH_W and crop_h == _PUBLISH_H:
        return cropped, (x, y, crop_w, crop_h)
    if crop_w >= _PUBLISH_W and crop_h >= _PUBLISH_H:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR
    resized = cv2.resize(cropped, (_PUBLISH_W, _PUBLISH_H), interpolation=interpolation)
    return resized, (x, y, crop_w, crop_h)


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


def _link_is_high_speed(speed_mbps: Optional[int]) -> bool:
    """Unknown speed is not treated as a failure; 12 Mbps cannot carry the mode."""
    return speed_mbps is None or speed_mbps >= _HIGH_SPEED_MBPS


def _capture_matches(frame, width: int, height: int) -> bool:
    return (
        frame is not None
        and getattr(frame, "ndim", 0) == 3
        and frame.shape[0] == height
        and frame.shape[1] == width
        and frame.shape[2] == 3
    )


def _fourcc_is_mjpg(code: int) -> bool:
    """``0`` means OpenCV did not report a fourcc."""
    if code == 0:
        return True
    chars = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    return chars == "MJPG"


def _usb_link_mbps(video_dev: str) -> Optional[int]:
    """USB device speed for a ``/dev/videoN`` node, or None if it cannot be read."""
    name = os.path.basename(video_dev)
    sysfs = "/sys/class/video4linux/{}/device".format(name)
    if not os.path.isdir(sysfs):
        return None
    cur = os.path.realpath(sysfs)
    for _ in range(8):
        speed_path = os.path.join(cur, "speed")
        if os.path.isfile(speed_path):
            try:
                with open(speed_path, "r", encoding="utf-8") as handle:
                    return int(handle.read().strip())
            except (OSError, ValueError):
                return None
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def _pack_pix_format(size: int, pix_offset: int, width: int, height: int, fourcc: int) -> bytearray:
    """Build a ``v4l2_format`` buffer. ``pix_offset`` is 8 on the 208-byte struct."""
    buf = bytearray(size)
    struct.pack_into("=I", buf, 0, _V4L_CAPTURE)
    struct.pack_into("=III", buf, pix_offset, width, height, fourcc)
    return buf


def _unpack_pix_format(buf: bytes, pix_offset: int):
    return struct.unpack_from("=III", buf, pix_offset)


def _set_v4l2_mode(path: str, width: int, height: int, fps: int):
    """Ask the driver for MJPG ``width``x``height`` at ``fps``.

    Returns ``(width, height, fourcc, fps)`` the driver wrote back, or None
    when the ioctl is unavailable. A clamped mode (160x120 on a full-speed
    link) is returned as-is so the caller can reject it.
    """
    fd = os.open(path, os.O_RDWR)
    try:
        accepted = None
        pix_offset = 8
        for size, request, offset in _FMT_IOCTLS:
            buf = _pack_pix_format(size, offset, width, height, _MJPG)
            try:
                fcntl.ioctl(fd, request, buf, True)
            except OSError as exc:
                if exc.errno in (errno.ENOTTY, errno.EINVAL):
                    continue
                return None
            accepted = buf
            pix_offset = offset
            break
        if accepted is None:
            return None
        got_w, got_h, got_fmt = _unpack_pix_format(accepted, pix_offset)
        got_fps = 0.0
        parm = bytearray(204)
        struct.pack_into("=I", parm, 0, _V4L_CAPTURE)
        struct.pack_into("=II", parm, 12, 1, int(fps))
        try:
            fcntl.ioctl(fd, _PARM_IOCTL, parm, True)
            num, den = struct.unpack_from("=II", parm, 12)
            if num > 0:
                got_fps = den / num
        except OSError:
            got_fps = 0.0
        return got_w, got_h, got_fmt, got_fps
    finally:
        os.close(fd)


def _capture_device_fd(path: str) -> Optional[int]:
    """Return the newest fd this process has open on ``path``.

    OpenCV does not expose the V4L2 descriptor. The capture thread uses it
    only to ask whether another filled buffer is already waiting.
    """
    try:
        target = os.path.realpath(path)
    except OSError:
        return None
    try:
        names = os.listdir("/proc/self/fd")
    except OSError:
        return None
    found = None
    for name in names:
        link = os.path.join("/proc/self/fd", name)
        try:
            if os.path.realpath(link) != target:
                continue
            number = int(name)
        except (OSError, ValueError):
            continue
        if found is None or number > found:
            found = number
    return found


def _find_stereo_device(vendor: str = STEREO_VENDOR, product: str = STEREO_PRODUCT) -> str:
    """Return /dev/videoN for the capture node (sysfs index 0) of this USB id."""
    root = "/sys/class/video4linux"
    for name in sorted(os.listdir(root)):
        vdir = os.path.join(root, name)
        try:
            with open(os.path.join(vdir, "index"), "r", encoding="utf-8") as handle:
                index = int(handle.read())
        except (OSError, ValueError):
            continue
        if index != 0:
            continue
        cur = os.path.realpath(os.path.join(vdir, "device"))
        for _ in range(8):
            vend = os.path.join(cur, "idVendor")
            prod = os.path.join(cur, "idProduct")
            if os.path.isfile(vend) and os.path.isfile(prod):
                with open(vend, "r", encoding="utf-8") as vend_handle:
                    vendor_id = vend_handle.read().strip()
                with open(prod, "r", encoding="utf-8") as prod_handle:
                    product_id = prod_handle.read().strip()
                if vendor_id == vendor and product_id == product:
                    return "/dev/" + name
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    raise RuntimeError("stereo camera {}:{} not found under {}".format(vendor, product, root))


def _resolve_stereo_target(device: str):
    """Return ``(device_path, opencv_target)`` for ``auto``, a path, or an index."""
    target = device if device else "auto"
    if target == "auto":
        target = _find_stereo_device()
    elif not str(target).startswith("/dev/"):
        target = int(target)
    if isinstance(target, int):
        return "/dev/video{}".format(target), target
    return target, target


class _FrameCapture:
    """Background reader. Only the newest finished frame is kept."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Optional[CapturedFrame] = None
        self._sequence = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.status = "starting"

    def take(self) -> Optional[CapturedFrame]:
        with self._lock:
            return self._frame

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=8.0)

    def _publish(
        self,
        color: Optional[bytes],
        depth: Optional[bytes] = None,
        right: Optional[bytes] = None,
    ) -> None:
        if not color and not depth and not right:
            return
        timestamp_ns = time.time_ns()
        with self._lock:
            self._sequence += 1
            self._frame = CapturedFrame(self._sequence, timestamp_ns, color, depth, right)


class RealSenseCapture(_FrameCapture):
    """RealSense color and depth. V4L color is used when the SDK cannot open."""

    def start(self) -> bool:
        self._thread = threading.Thread(target=self._run, name="realsense", daemon=True)
        self._thread.start()
        return True

    def _run(self) -> None:
        try:
            self._run_v4l()
            return
        except Exception as exc:
            if self._stop.is_set():
                return
            print("[RealSense] V4L unavailable ({}); using SDK".format(exc))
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
            print("[RealSense] {} serial {} capture ready".format(name, serial))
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
                self._publish(_encode_color(color_image), _encode_depth(depth_image))
        except Exception as exc:
            self.status = "not streaming: {}".format(exc)
            print("[RealSense] capture stopped: {}".format(exc))
        finally:
            if self.status == "streaming":
                try:
                    pipeline.stop()
                except Exception:
                    pass

    def _color_device(self) -> str:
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
                raise RuntimeError("cannot open {}".format(device))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, COLOR_SIZE[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, COLOR_SIZE[1])
            capture.set(cv2.CAP_PROP_FPS, FPS)
            self.status = "streaming color via V4L; depth unavailable"
            print("[RealSense] color {} capture ready".format(device))
            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok or frame is None or frame.size == 0:
                    continue
                self._publish(_encode_bgr(frame))
        except Exception as exc:
            if self.status.startswith("streaming"):
                self.status = "not streaming: {}".format(exc)
                print("[RealSense] capture stopped: {}".format(exc))
                return
            raise
        finally:
            capture.release()


class StereoCapture(_FrameCapture):
    """Side-by-side UVC stereo. Reopens until stop when the mode drops."""

    _buffer_size = 1

    def __init__(self, device: str = "auto") -> None:
        super().__init__()
        self._device = device or "auto"
        self._eye_w = 1280 if CROP_MODE else COLOR_SIZE[0]
        self._eye_h = 720 if CROP_MODE else COLOR_SIZE[1]
        self._capture_w = self._eye_w * 2
        self._device_path = ""
        self._opencv_target = self._device
        self._buffer_count = self._buffer_size
        self._capture_fd: Optional[int] = None
        self._read_misses = 0
        self._last_link_check = 0.0
        self._crop_logged = False
        if CROP_MODE:
            print(
                "Crop mode: stereo eye {}x{}, window x={} y={} w={} h={}, publish {}x{}".format(
                    self._eye_w,
                    self._eye_h,
                    CROP_X,
                    CROP_Y,
                    CROP_W,
                    CROP_H,
                    _PUBLISH_W,
                    _PUBLISH_H,
                )
            )

    def start(self) -> bool:
        self._thread = threading.Thread(target=self._run, name="stereo", daemon=True)
        self._thread.start()
        return True

    def _mode_error(self, detail: str) -> StereoModeUnavailable:
        return StereoModeUnavailable(
            "holding MJPG {}x{}@{}: {}".format(self._capture_w, self._eye_h, FPS, detail)
        )

    def _run(self) -> None:
        retry_log = 0.0
        while not self._stop.is_set():
            capture = None
            try:
                capture = self._open()
                self.status = "streaming"
                self._read(capture)
                if self._stop.is_set():
                    return
            except Exception as exc:
                if self._stop.is_set():
                    return
                if self.status.startswith("streaming") or self.status.startswith("reconnecting"):
                    self.status = "reconnecting: {}".format(exc)
                now = time.monotonic()
                if now - retry_log >= 5.0:
                    retry_log = now
                    print(
                        "[Stereo] {}; retrying {}x{}@{}".format(
                            exc, self._eye_w, self._eye_h, FPS
                        )
                    )
            finally:
                if capture is not None:
                    capture.release()
            if self._stop.wait(_STEREO_RETRY_S):
                return

    def _open(self):
        import cv2

        path, target = _resolve_stereo_target(self._device)
        self._device_path = path
        self._opencv_target = target
        speed = _usb_link_mbps(path) if os.path.exists(path) else None
        if not _link_is_high_speed(speed):
            raise self._mode_error("USB link is {} Mbps, {} cannot carry the mode".format(speed, path))
        if os.path.exists(path):
            negotiated = _set_v4l2_mode(path, self._capture_w, self._eye_h, FPS)
            if negotiated is not None:
                got_w, got_h, got_fmt, _got_fps = negotiated
                if got_w != self._capture_w or got_h != self._eye_h or not _fourcc_is_mjpg(got_fmt):
                    raise self._mode_error(
                        "driver negotiated {}x{} fourcc={:#x}, wanted MJPG {}x{}".format(
                            got_w, got_h, got_fmt, self._capture_w, self._eye_h
                        )
                    )

        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        capture = cv2.VideoCapture(target, backend)
        try:
            if not capture.isOpened():
                raise RuntimeError(
                    "Failed to open stereo camera {!r}. "
                    "Check that the device exists and is not already streaming.".format(target)
                )
            # Each cap.set is its own VIDIOC_S_FMT. Setting MJPG after the frame
            # interval resets this camera to 10 fps, so the interval stays last.
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            capture.set(cv2.CAP_PROP_BUFFERSIZE, self._buffer_size)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._capture_w)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._eye_h)
            capture.set(cv2.CAP_PROP_FOURCC, fourcc)
            capture.set(cv2.CAP_PROP_FPS, FPS)

            frame = None
            for _ in range(15):
                if self._stop.is_set():
                    raise self._mode_error("camera stopped during open")
                ok, frame = capture.read()
                if ok and frame is not None:
                    break
                if self._stop.wait(0.05):
                    raise self._mode_error("camera stopped during open")

            got_w = int(frame.shape[1]) if frame is not None else 0
            got_h = int(frame.shape[0]) if frame is not None else 0
            got_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            got_four = int(capture.get(cv2.CAP_PROP_FOURCC) or 0)
            got_buffers = int(capture.get(cv2.CAP_PROP_BUFFERSIZE) or 0)
            self._buffer_count = got_buffers if got_buffers > 0 else self._buffer_size
            if not _capture_matches(frame, self._capture_w, self._eye_h) or not _fourcc_is_mjpg(got_four):
                raise self._mode_error(
                    "capture is {}x{} fourcc={:#x}, wanted MJPG {}x{}".format(
                        got_w, got_h, got_four, self._capture_w, self._eye_h
                    )
                )
        except Exception:
            capture.release()
            raise

        self._read_misses = 0
        self._last_link_check = time.monotonic()
        speed_txt = "{} Mbps".format(speed) if speed is not None else "unknown"
        print("[Stereo] camera locked: {}".format(path))
        print(
            "  Capture: MJPG {}x{} @{:.2f} fps, buffers {}, each eye {}x{}, USB {}".format(
                self._capture_w,
                self._eye_h,
                got_fps,
                self._buffer_count,
                self._eye_w,
                self._eye_h,
                speed_txt,
            )
        )
        return capture

    def _check_link(self, capture) -> None:
        import cv2

        now = time.monotonic()
        if now - self._last_link_check < 0.5:
            return
        self._last_link_check = now
        speed = _usb_link_mbps(self._device_path)
        if not _link_is_high_speed(speed):
            raise self._mode_error("USB link dropped to {} Mbps".format(speed))
        got_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        got_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if (got_w and got_h) and (got_w != self._capture_w or got_h != self._eye_h):
            raise self._mode_error("driver format changed to {}x{}".format(got_w, got_h))

    def _read(self, capture) -> None:
        while not self._stop.is_set():
            self._check_link(capture)
            ok, frame = capture.read()
            if not ok or frame is None:
                self._read_misses += 1
                if self._read_misses >= 3:
                    raise self._mode_error("capture read failed")
                continue
            self._read_misses = 0
            if not _capture_matches(frame, self._capture_w, self._eye_h):
                raise self._mode_error(
                    "frame is {}x{}, wanted {}x{}".format(
                        frame.shape[1], frame.shape[0], self._capture_w, self._eye_h
                    )
                )
            mid = frame.shape[1] // 2
            left = frame[:, :mid]
            right = frame[:, mid:]
            if CROP_MODE:
                left, left_window = _crop_resize(left)
                right, right_window = _crop_resize(right)
                if not self._crop_logged:
                    self._crop_logged = True
                    print(
                        "[Stereo] crop -> {}x{}: left window x={} y={} w={} h={}; "
                        "right window x={} y={} w={} h={}".format(
                            _PUBLISH_W,
                            _PUBLISH_H,
                            left_window[0],
                            left_window[1],
                            left_window[2],
                            left_window[3],
                            right_window[0],
                            right_window[1],
                            right_window[2],
                            right_window[3],
                        )
                    )
            self._publish(_encode_bgr(left), right=_encode_bgr(right))


class StereoLeftCapture(StereoCapture):
    """Left eye only. Crop and JPEG run on a worker so capture can keep reading."""

    _buffer_size = 2

    def __init__(self, device: str = "auto") -> None:
        super().__init__(device)
        # The camera's single-eye 1280x720 MJPG mode delivers the right sensor,
        # so capture the packed pair and keep its left half.
        self._buffer_count = self._buffer_size
        self._pending = None
        self._pending_lock = threading.Lock()
        self._pending_ready = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._fd_warned = False

    def _open(self):
        self._capture_fd = None
        capture = super()._open()
        self._capture_fd = _capture_device_fd(self._device_path)
        if self._capture_fd is None and not self._fd_warned:
            self._fd_warned = True
            print("[StereoLeft] capture fd not found; queued frames will not be drained")
        return capture

    def _frame_is_queued(self) -> bool:
        fd = self._capture_fd
        if fd is None:
            return False
        try:
            readable, _, _ = select.select([fd], [], [], 0)
        except (OSError, ValueError):
            return False
        return bool(readable)

    def start(self) -> bool:
        self._worker = threading.Thread(target=self._process, name="stereo-left", daemon=True)
        self._worker.start()
        self._thread = threading.Thread(target=self._run, name="stereo-left-capture", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        super().stop()
        if self._worker is not None:
            self._worker.join(timeout=2.0)

    def _submit(self, eye) -> None:
        with self._pending_lock:
            self._pending = eye
            self._pending_ready.set()

    def _take_pending(self):
        with self._pending_lock:
            eye = self._pending
            self._pending = None
            self._pending_ready.clear()
            return eye

    def _process(self) -> None:
        while not self._stop.is_set():
            if not self._pending_ready.wait(0.05):
                continue
            eye = self._take_pending()
            if eye is None:
                continue
            if CROP_MODE:
                eye, window = _crop_resize(eye)
                if not self._crop_logged:
                    self._crop_logged = True
                    print(
                        "[StereoLeft] crop -> {}x{}: window x={} y={} w={} h={}".format(
                            _PUBLISH_W,
                            _PUBLISH_H,
                            window[0],
                            window[1],
                            window[2],
                            window[3],
                        )
                    )
            self._publish(_encode_bgr(eye))

    def _read(self, capture) -> None:
        while not self._stop.is_set():
            self._check_link(capture)
            ok, frame = capture.read()
            if not ok or frame is None:
                self._read_misses += 1
                if self._read_misses >= 3:
                    raise self._mode_error("capture read failed")
                continue
            self._read_misses = 0
            # A second blocking read would wait for the next exposure when the
            # queue is empty and cut the send rate in half. Only take a frame
            # that V4L2 has already finished.
            for _ in range(max(0, self._buffer_count - 1)):
                if self._stop.is_set() or not self._frame_is_queued():
                    break
                ok, newer = capture.read()
                if not ok or newer is None:
                    break
                frame = newer
            if not _capture_matches(frame, self._capture_w, self._eye_h):
                raise self._mode_error(
                    "frame is {}x{}, wanted {}x{}".format(
                        frame.shape[1], frame.shape[0], self._capture_w, self._eye_h
                    )
                )
            self._submit(frame[:, : frame.shape[1] // 2].copy())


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


class CameraRelay:
    """TCP start/stop control with UDP image delivery to the control peer."""

    def __init__(self, port: int, camera: str = "realsense", device: str = "auto") -> None:
        self._port = int(port)
        self._camera = camera
        self._device = device
        if camera == "stereo_left":
            self._name = "StereoLeft"
        elif camera == "stereo":
            self._name = "Stereo"
        else:
            self._name = "RealSense"
        self.bound_port = 0
        self.ready = threading.Event()
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._generation = 0
        self._client: Optional[socket.socket] = None
        self._capture: Optional[_FrameCapture] = None
        self._target: Optional[tuple] = None
        self._capture_lock = threading.Lock()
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
            print(
                "[{}] cannot bind TCP control port {}: {}".format(self._name, self._port, exc),
                file=sys.stderr,
            )
            return 1
        self._listen = listen
        self.bound_port = listen.getsockname()[1]
        self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        self._send_thread = threading.Thread(target=self._send_loop, name="camera-udp", daemon=True)
        self._send_thread.start()
        self.ready.set()
        print(
            "[{}] TCP control on 0.0.0.0:{} ({})".format(
                self._name, self.bound_port, _description(self._camera)
            )
        )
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

    def _new_capture(self) -> _FrameCapture:
        if self._camera == "stereo_left":
            return StereoLeftCapture(self._device)
        if self._camera == "stereo":
            return StereoCapture(self._device)
        return RealSenseCapture()

    def _accept(self, conn: socket.socket, addr: tuple) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # A peer that connects and leaves without a command must not replace
        # the client that is already streaming.
        conn.settimeout(5.0)
        threading.Thread(
            target=self._serve_client,
            args=(conn, addr),
            name="camera-control",
            daemon=True,
        ).start()

    def _claim_client(self, conn: socket.socket, addr: tuple) -> int:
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
        print("[{}] control connection from {}:{}".format(self._name, addr[0], addr[1]))
        return generation

    def _serve_client(self, conn: socket.socket, addr: tuple) -> None:
        generation = 0
        current = False
        try:
            while not self._stopped.is_set():
                try:
                    line = _read_line(conn)
                except ValueError as exc:
                    _reply(conn, False, str(exc))
                    if generation == 0:
                        return
                    continue
                if line is None:
                    return
                if generation == 0:
                    try:
                        command, udp_port = parse_command(line)
                    except ValueError as exc:
                        _reply(conn, False, str(exc))
                        continue
                    if command == "noop":
                        continue
                    conn.settimeout(None)
                    generation = self._claim_client(conn, addr)
                    if command == "stop":
                        self._stop_stream()
                        _reply(conn, True)
                        continue
                    if not self._dispatch_start(conn, addr, generation, int(udp_port)):
                        return
                    continue
                with self._lock:
                    if self._generation != generation:
                        return
                if not self._dispatch(line, conn, addr, generation):
                    return
        finally:
            if generation != 0:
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
                print("[{}] control closed; UDP stopped".format(self._name))

    def _dispatch_start(self, conn: socket.socket, addr: tuple, generation: int, udp_port: int) -> bool:
        result = self._begin_stream(generation, addr[0], int(udp_port))
        if result is _SUPERSEDED:
            return False
        if result:
            _reply(conn, False, str(result))
        else:
            _reply(conn, True)
        return True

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
        # One opener at a time. A newer start waits until the previous
        # VideoCapture has released /dev/videoN.
        with self._capture_lock:
            with self._lock:
                if self._generation != generation or self._stopped.is_set():
                    return _SUPERSEDED
                current = self._capture
                streaming = current is not None and current.status.startswith("streaming")
                if streaming:
                    self._target = (host, udp_port)
            if streaming:
                print("[{}] UDP target {}:{} ({})".format(self._name, host, udp_port, current.status))
                return None
            self._stop_stream()
            capture = self._new_capture()
            capture.start()
            ready = self._wait_until_ready(capture, generation)
            still_current = False
            with self._lock:
                still_current = self._generation == generation and not self._stopped.is_set()
                if still_current and ready:
                    self._capture = capture
                    self._target = (host, udp_port)
            if not still_current:
                capture.stop()
                return _SUPERSEDED
            if not ready:
                capture.stop()
                if capture.status == "starting" or capture.status.startswith("reconnecting"):
                    return "capture did not start"
                return capture.status
            print("[{}] UDP target {}:{} ({})".format(self._name, host, udp_port, capture.status))
            return None

    def _wait_until_ready(self, capture: _FrameCapture, generation: int) -> bool:
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._stopped.is_set():
                return False
            with self._lock:
                if self._generation != generation:
                    return False
            status = capture.status
            if status.startswith("streaming"):
                return True
            if status.startswith("not streaming"):
                return False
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
        last_rate = last_stat
        last_rate_frames = 0
        last_capture: Optional[_FrameCapture] = None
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
                if frame.right:
                    pieces.append((STREAM_RIGHT, frame.right))
                try:
                    for stream_id, payload in pieces:
                        for packet in iter_datagrams(
                            stream_id, frame.sequence, frame.timestamp_ns, payload
                        ):
                            self._udp.sendto(packet, target)
                            datagrams += 1
                except OSError as exc:
                    print("[{}] UDP send failed: {}".format(self._name, exc))
                    time.sleep(0.05)
                else:
                    last_sequence = frame.sequence
                    if pieces:
                        frames += 1
                        sent_frame = True
            now = time.monotonic()
            if now - last_rate >= 1.0:
                elapsed_rate = now - last_rate
                hz = round((frames - last_rate_frames) / elapsed_rate, 1) if elapsed_rate > 0 else 0.0
                temporary = CAMERA_STATS_PATH + ".tmp"
                with open(temporary, "w", encoding="utf-8") as handle:
                    json.dump({"hz": hz}, handle)
                os.replace(temporary, CAMERA_STATS_PATH)
                last_rate_frames = frames
                last_rate = now
            if now - last_stat >= 5.0:
                elapsed = now - last_stat
                status = capture.status if capture is not None else "idle"
                target_text = "none" if target is None else "{}:{}".format(target[0], target[1])
                print(
                    "[{}] tx: {:.0f}Hz, {:.0f} datagrams/s | "
                    "frames={} datagrams={} | target={} | {}".format(
                        self._name,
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
    parser = argparse.ArgumentParser(description="RealSense or stereo TCP control and UDP image relay")
    parser.add_argument(
        "--camera",
        choices=("realsense", "stereo", "stereo_left"),
        default="realsense",
        help="capture source (default realsense)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="stereo device: auto, /dev/videoN, or a V4L index (default auto)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="TCP control port (default {})".format(DEFAULT_PORT),
    )
    args = parser.parse_args(argv)
    if args.port <= 0 or args.port > 65535:
        parser.error("--port must be a valid TCP port")
    return args


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    relay = CameraRelay(args.port, args.camera, args.device)

    def handle_signal(_signum: int, _frame: object) -> None:
        relay.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    try:
        return relay.run()
    finally:
        print("[{}] shutdown complete".format(relay._name))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
