"""Shrink 1440-byte packed teleop headers to 1280 and publish them to the G1.

The local Pico socket keeps sending 1440-byte headers. This side path is what
the onboard native g1_deploy_onnx_ref can parse. The G1 binds the subscriber;
this process connects, matching the direction used by zmq_robot_channel.hpp.
It does not use that channel's 5561 lowcmd port.
"""

from __future__ import annotations

import json

import zmq

HEADER_IN = 1440
HEADER_OUT = 1280
TOPICS = ("manager_state", "command", "planner", "pose", "xrt")
# Fields the 1280-byte deploy build does not read. Removed only when the JSON
# itself does not fit in HEADER_OUT, together with their payload bytes.
DROP_FIELDS = frozenset(
    {
        "xrt_body_pose",
        "gmr_joint_pos",
        "gmr_valid",
        "pico_dt",
        "pico_fps",
        "timestamp_realtime",
        "timestamp_monotonic",
        "send_monotonic",
    }
)
_ELEMENT_SIZE = {
    "f64": 8,
    "i64": 8,
    "f32": 4,
    "i32": 4,
    "i16": 2,
    "f16": 2,
    "i8": 1,
    "u8": 1,
    "bool": 1,
}


class NullPackedPublisher:
    """No-op used when the G1 host is not configured."""

    def send(self, message: bytes) -> None:
        return

    def close(self) -> None:
        return


class WifiPackedPublisher:
    """PUB that connects to the G1 relay and never blocks the caller."""

    def __init__(self, host: str, port: int = 5571):
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.SNDHWM, 10)
        self._socket.connect(f"tcp://{host}:{port}")
        self._drop_logged = False

    def send(self, message: bytes) -> None:
        shrunk = shrink_packed_header(message)
        if shrunk is None:
            if not self._drop_logged:
                print("[WifiPacked] dropped a frame: header does not fit in 1280 bytes")
                self._drop_logged = True
            return
        try:
            self._socket.send(shrunk, flags=zmq.NOBLOCK)
        except zmq.Again:
            return
        except zmq.ZMQError as exc:
            if not self._drop_logged:
                print(f"[WifiPacked] send failed: {exc}")
                self._drop_logged = True

    def close(self) -> None:
        self._socket.close(linger=0)
        self._context.term()


def open_packed_wifi(host: str, port: int = 5571) -> WifiPackedPublisher | NullPackedPublisher:
    host = (host or "").strip()
    if not host:
        return NullPackedPublisher()
    print(f"[WifiPacked] PUB connect tcp://{host}:{port}")
    return WifiPackedPublisher(host, port)


def shrink_packed_header(message: bytes) -> bytes | None:
    """Return topic + 1280-byte header + payload, or None if it cannot fit."""
    topic = _match_topic(message)
    if topic is None:
        return None
    rest = message[len(topic) :]
    if len(rest) < HEADER_IN:
        return None
    header_pad = rest[:HEADER_IN]
    payload = rest[HEADER_IN:]
    json_end = header_pad.find(b"\x00")
    if json_end < 0:
        json_end = HEADER_IN
    if json_end <= HEADER_OUT:
        return topic + header_pad[:json_end].ljust(HEADER_OUT, b"\x00") + payload
    try:
        decoded = json.loads(header_pad[:json_end])
    except json.JSONDecodeError:
        return None
    fields = decoded.get("fields")
    if not isinstance(fields, list):
        return None
    pieces = _split_payload(fields, payload)
    if pieces is None:
        return None
    kept_fields = []
    kept_payload = []
    for field, blob in zip(fields, pieces):
        name = field.get("name")
        if isinstance(name, str) and name in DROP_FIELDS:
            continue
        kept_fields.append(field)
        kept_payload.append(blob)
    rebuilt = {
        "v": decoded.get("v", 1),
        "endian": decoded.get("endian", "le"),
        "count": decoded.get("count", 1),
        "fields": kept_fields,
    }
    raw = json.dumps(rebuilt, separators=(",", ":")).encode("utf-8")
    if len(raw) > HEADER_OUT:
        return None
    return topic + raw.ljust(HEADER_OUT, b"\x00") + b"".join(kept_payload)


def _match_topic(message: bytes) -> bytes | None:
    for name in TOPICS:
        prefix = name.encode("ascii")
        if message.startswith(prefix):
            return prefix
    return None


def _field_nbytes(field: dict) -> int | None:
    dtype = field.get("dtype")
    shape = field.get("shape")
    if not isinstance(dtype, str) or not isinstance(shape, list):
        return None
    size = _ELEMENT_SIZE.get(dtype, 4)
    count = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            return None
        count *= dim
    return count * size


def _split_payload(fields: list, payload: bytes) -> list[bytes] | None:
    pieces = []
    offset = 0
    for field in fields:
        if not isinstance(field, dict):
            return None
        nbytes = _field_nbytes(field)
        if nbytes is None or offset + nbytes > len(payload):
            return None
        pieces.append(payload[offset : offset + nbytes])
        offset += nbytes
    return pieces


def _self_check() -> None:
    """Build a 1440-byte pose frame and check the 1280-byte layout."""
    import struct

    def pack(topic: str, fields: list, blobs: list[bytes]) -> bytes:
        header = {"v": 3, "endian": "le", "count": 1, "fields": fields}
        raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if len(raw) > HEADER_IN:
            raise RuntimeError(f"fixture header is {len(raw)} bytes")
        return topic.encode("ascii") + raw.ljust(HEADER_IN, b"\x00") + b"".join(blobs)

    command_fields = [
        {"name": "start", "dtype": "u8", "shape": [1]},
        {"name": "stop", "dtype": "u8", "shape": [1]},
        {"name": "planner", "dtype": "u8", "shape": [1]},
    ]
    command_blobs = [b"\x01", b"\x00", b"\x00"]
    command = pack("command", command_fields, command_blobs)
    shrunk_command = shrink_packed_header(command)
    if shrunk_command is None:
        raise RuntimeError("command shrink failed")
    if shrunk_command[len("command") + HEADER_OUT :] != b"".join(command_blobs):
        raise RuntimeError("command payload moved")

    joint = struct.pack("<" + "f" * 4, 1.0, 2.0, 3.0, 4.0)
    smpl = struct.pack("<" + "f" * 2, 0.25, -0.5)
    frame = struct.pack("<q", 7)
    extra = b"\x11\x22\x33\x44\x55\x66\x77\x88"
    kept_fields = [
        {"name": "joint_pos", "dtype": "f32", "shape": [4]},
        {"name": "smpl_pose", "dtype": "f32", "shape": [2]},
        {"name": "frame_index", "dtype": "i64", "shape": [1]},
    ]
    kept_blobs = [joint, smpl, frame]
    # Repeat an unused field until the JSON exceeds 1280 so the drop path runs.
    extras = 0
    while extras <= 200:
        extra_fields = [{"name": "send_monotonic", "dtype": "f64", "shape": [1]}] * extras
        raw = json.dumps(
            {"v": 3, "endian": "le", "count": 1, "fields": kept_fields + extra_fields},
            separators=(",", ":"),
        ).encode("utf-8")
        if len(raw) > HEADER_OUT:
            fields = kept_fields + extra_fields
            blobs = kept_blobs + [extra] * extras
            break
        extras += 1
    else:
        raise RuntimeError("could not grow the fixture header past 1280 bytes")
    pose = pack("pose", fields, blobs)
    if pose[4:].find(b"\x00") <= HEADER_OUT:
        raise RuntimeError("fixture JSON must exceed 1280 bytes")
    shrunk = shrink_packed_header(pose)
    if shrunk is None:
        raise RuntimeError("pose shrink failed")
    kept = b"".join(blobs[:3])
    if len(shrunk) != len("pose") + HEADER_OUT + len(kept):
        raise RuntimeError(f"unexpected shrunk length {len(shrunk)}")
    body = shrunk[len("pose") :]
    header_json = body[:HEADER_OUT].split(b"\x00", 1)[0]
    decoded = json.loads(header_json)
    names = [field["name"] for field in decoded["fields"]]
    if names != ["joint_pos", "smpl_pose", "frame_index"]:
        raise RuntimeError(f"unexpected fields {names}")
    payload = body[HEADER_OUT:]
    if payload != kept:
        raise RuntimeError("pose payload bytes shifted")
    offset = 0
    for field, blob in zip(decoded["fields"], (joint, smpl, frame)):
        size = _field_nbytes(field)
        if payload[offset : offset + size] != blob:
            raise RuntimeError(f"field {field['name']} misaligned")
        offset += size
    print("packed_wifi self-check ok")


if __name__ == "__main__":
    _self_check()
