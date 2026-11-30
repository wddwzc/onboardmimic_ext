"""Side-by-side USB stereo camera.

One UVC stream carries both eyes packed left-to-right. ``image_dim`` is one
eye, so 640x480 is captured as MJPG 1280x480. Frames that are not that size
are dropped. A full-speed (12 Mbps) link only offers 160x120; publishing it
would look like a blurry 640x480. The sensor keeps retrying until the device
accepts the requested size again. Frame rate is requested, not enforced:
a bandwidth drop changes the size as well.
"""

import errno
import fcntl
import os
import struct
import sys
import time
from typing import Any

import cv2
import numpy as np

try:
    import gymnasium as gym
except ImportError:
    gym = None  # type: ignore[assignment]

from gear_sonic.camera.sensor import Sensor
from gear_sonic.camera.sensor_server import CameraMountPosition

VENDOR = "1bcf"
PRODUCT = "2d4f"
HOLDING_MODE = "holding 640x480@30"
HIGH_SPEED_MBPS = 480
MJPG = 0x47504A4D  # V4L2_PIX_FMT_MJPEG
# v4l2_format begins with a 4-byte type. The union is 8-byte aligned, so the
# pixel fields start at byte 8 and the struct is 208 bytes (VIDIOC_S_FMT
# 0xC0D05605). Reading them at byte 4 turns a real 640x480 MJPG result into
# 1280x640 fourcc 0x1e0. The 204-byte request is the older layout with no padding.
_FMT_IOCTLS = (
    (208, 0xC0D05605, 8),
    (204, 0xC0CC5605, 4),
)
_PARM_IOCTL = 0xC0CC5616  # VIDIOC_S_PARM, struct v4l2_streamparm is 204 bytes
_CAPTURE = 1  # V4L2_BUF_TYPE_VIDEO_CAPTURE


class StereoModeUnavailable(RuntimeError):
    """The open device is not delivering the requested capture mode."""


def link_is_high_speed(speed_mbps: int | None) -> bool:
    """Unknown speed is not treated as a failure; 12 Mbps cannot carry the mode."""
    return speed_mbps is None or speed_mbps >= HIGH_SPEED_MBPS


def capture_matches(frame: np.ndarray | None, width: int, height: int) -> bool:
    return (
        frame is not None
        and frame.ndim == 3
        and frame.shape[0] == height
        and frame.shape[1] == width
        and frame.shape[2] == 3
    )


def fourcc_is_mjpg(code: int) -> bool:
    """``0`` means OpenCV did not report a fourcc."""
    if code == 0:
        return True
    chars = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    return chars == "MJPG"


def usb_link_mbps(video_dev: str) -> int | None:
    """USB device speed for a ``/dev/videoN`` node, or None if it cannot be read."""
    name = os.path.basename(video_dev)
    sysfs = f"/sys/class/video4linux/{name}/device"
    if not os.path.isdir(sysfs):
        return None
    cur = os.path.realpath(sysfs)
    for _ in range(8):
        speed_path = os.path.join(cur, "speed")
        if os.path.isfile(speed_path):
            try:
                with open(speed_path) as fh:
                    return int(fh.read().strip())
            except (OSError, ValueError):
                return None
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def pack_pix_format(size: int, pix_offset: int, width: int, height: int, fourcc: int) -> bytearray:
    """Build a ``v4l2_format`` buffer. ``pix_offset`` is 8 on the 208-byte struct."""
    buf = bytearray(size)
    struct.pack_into("=I", buf, 0, _CAPTURE)
    struct.pack_into("=III", buf, pix_offset, width, height, fourcc)
    return buf


def unpack_pix_format(buf: bytes, pix_offset: int) -> tuple[int, int, int]:
    width, height, fourcc = struct.unpack_from("=III", buf, pix_offset)
    return width, height, fourcc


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
            buf = pack_pix_format(size, offset, width, height, MJPG)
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
        got_w, got_h, got_fmt = unpack_pix_format(accepted, pix_offset)
        got_fps = 0.0
        parm = bytearray(204)
        struct.pack_into("=I", parm, 0, _CAPTURE)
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


def find_capture_device(vendor: str = VENDOR, product: str = PRODUCT) -> str:
    """Return /dev/videoN for the capture node (sysfs index 0) of this USB id."""
    root = "/sys/class/video4linux"
    for name in sorted(os.listdir(root)):
        vdir = os.path.join(root, name)
        try:
            with open(os.path.join(vdir, "index")) as fh:
                index = int(fh.read())
        except (OSError, ValueError):
            continue
        if index != 0:
            continue
        cur = os.path.realpath(os.path.join(vdir, "device"))
        for _ in range(8):
            vend = os.path.join(cur, "idVendor")
            prod = os.path.join(cur, "idProduct")
            if os.path.isfile(vend) and os.path.isfile(prod):
                with open(vend) as vend_fh, open(prod) as prod_fh:
                    if vend_fh.read().strip() == vendor and prod_fh.read().strip() == product:
                        return "/dev/" + name
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    raise RuntimeError(f"stereo camera {vendor}:{product} not found under {root}")


class StereoSbsConfig:
    """Configuration for a side-by-side stereo USB camera."""

    image_dim: tuple = (640, 480)
    """Size of one eye. The UVC frame is twice as wide and is never scaled."""

    fps: int = 30
    device: str | int = "auto"
    """``auto`` selects USB 1bcf:2d4f. Otherwise a ``/dev/video*`` path or index."""


class StereoSbsSensor(Sensor):
    """OpenCV sensor that splits one side-by-side UVC frame into two eyes."""

    def __init__(
        self,
        config: StereoSbsConfig = StereoSbsConfig(),
        mount_position: str = CameraMountPosition.HEAD.value,
        device: str | int | None = None,
    ):
        self.config = config
        self.mount_position = mount_position
        self.right_key = f"{mount_position}_right"
        self.cap: cv2.VideoCapture | None = None
        self._read_misses = 0
        self._last_link_check = 0.0

        target = device if device is not None else config.device
        if target is None or target == "auto":
            target = find_capture_device()
        elif isinstance(target, str) and not target.startswith("/dev/"):
            target = int(target)

        if isinstance(target, int):
            self.device_path = f"/dev/video{target}"
        else:
            self.device_path = target
        self._capture_target: str | int = target

        eye_w, eye_h = config.image_dim
        self._eye_w = int(eye_w)
        self._eye_h = int(eye_h)
        self._capture_w = self._eye_w * 2
        self._fps = int(config.fps)
        try:
            self._open_locked()
        except Exception:
            self.close()
            raise

    def _mode_error(self, detail: str) -> StereoModeUnavailable:
        return StereoModeUnavailable(f"{HOLDING_MODE}: {detail}")

    def _open_locked(self) -> None:
        eye_w, eye_h = self._eye_w, self._eye_h
        capture_w = self._capture_w
        fps = self._fps
        path = self.device_path

        speed = usb_link_mbps(path) if os.path.exists(path) else None
        if not link_is_high_speed(speed):
            raise self._mode_error(f"USB link is {speed} Mbps, {path} cannot carry the mode")

        if os.path.exists(path):
            negotiated = _set_v4l2_mode(path, capture_w, eye_h, fps)
            if negotiated is not None:
                got_w, got_h, got_fmt, _got_fps = negotiated
                if got_w != capture_w or got_h != eye_h or not fourcc_is_mjpg(got_fmt):
                    raise self._mode_error(
                        f"driver negotiated {got_w}x{got_h} fourcc={got_fmt:#x}, "
                        f"wanted MJPG {capture_w}x{eye_h}"
                    )

        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self._capture_target, backend)
        self.cap = cap
        if not cap.isOpened():
            raise RuntimeError(
                f"Failed to open stereo camera {self._capture_target!r}. "
                "Check that the device exists and is not already streaming."
            )

        # Each cap.set is its own VIDIOC_S_FMT. Setting MJPG after the frame
        # interval resets this camera to 10 fps, so the interval stays last.
        # One buffer is requested first: the queue then holds only the newest
        # frame, and a frame that is not read in time is dropped.
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, eye_h)
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        cap.set(cv2.CAP_PROP_FPS, fps)

        frame = None
        for _ in range(15):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)

        got_w = int(frame.shape[1]) if frame is not None else 0
        got_h = int(frame.shape[0]) if frame is not None else 0
        got_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        got_four = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        if not capture_matches(frame, capture_w, eye_h) or not fourcc_is_mjpg(got_four):
            raise self._mode_error(
                f"capture is {got_w}x{got_h} fourcc={got_four:#x}, "
                f"wanted MJPG {capture_w}x{eye_h}"
            )

        self._read_misses = 0
        self._last_link_check = time.monotonic()
        speed_txt = f"{speed} Mbps" if speed is not None else "unknown"
        print(f"[{self.mount_position}] Stereo camera locked: {path}")
        print(
            f"  Capture: MJPG {capture_w}x{eye_h} @{got_fps:.2f} fps, "
            f"each eye {eye_w}x{eye_h}, USB {speed_txt}"
        )

    def _check_link(self) -> None:
        now = time.monotonic()
        if now - self._last_link_check < 0.5:
            return
        self._last_link_check = now
        cap = self.cap
        if cap is None:
            raise self._mode_error("camera is closed")
        speed = usb_link_mbps(self.device_path)
        if not link_is_high_speed(speed):
            raise self._mode_error(f"USB link dropped to {speed} Mbps")
        got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if (got_w and got_h) and (got_w != self._capture_w or got_h != self._eye_h):
            raise self._mode_error(f"driver format changed to {got_w}x{got_h}")

    def _eye(self, eye: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(eye, cv2.COLOR_BGR2RGB)

    def read(self) -> dict[str, Any] | None:
        if self.cap is None:
            raise self._mode_error("camera is closed")
        try:
            self._check_link()
            ret, frame = self.cap.read()
        except Exception:
            self.close()
            raise
        if not ret or frame is None:
            self._read_misses += 1
            if self._read_misses >= 3:
                self.close()
                raise self._mode_error("capture read failed")
            return None

        self._read_misses = 0
        if not capture_matches(frame, self._capture_w, self._eye_h):
            self.close()
            raise self._mode_error(
                f"frame is {frame.shape[1]}x{frame.shape[0]}, "
                f"wanted {self._capture_w}x{self._eye_h}"
            )

        mid = frame.shape[1] // 2
        wall = time.time()
        return {
            "timestamps": {self.mount_position: wall, self.right_key: wall},
            "images": {
                self.mount_position: self._eye(frame[:, :mid]),
                self.right_key: self._eye(frame[:, mid:]),
            },
        }

    def serialize(self, data: dict[str, Any]) -> dict[str, Any]:
        from gear_sonic.camera.sensor_server import ImageMessageSchema

        serialized_msg = ImageMessageSchema(timestamps=data["timestamps"], images=data["images"])
        return serialized_msg.serialize()

    def observation_space(self):
        if gym is None:
            return None
        eye = gym.spaces.Box(
            low=0, high=255, shape=(self._eye_h, self._eye_w, 3), dtype=np.uint8
        )
        return gym.spaces.Dict({"color_image": eye, "right_color_image": eye})

    def close(self):
        cap = self.cap
        self.cap = None
        if cap is not None:
            cap.release()
