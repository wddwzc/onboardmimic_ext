"""Per-topic UDP payloads for the full-state bridge.

Each datagram is one topic. Layout is little-endian and tightly packed:

    magic (4) | version (uint16) | topic_len (uint16) | topic | sequence (uint32) | body

LowState and SportModeState bodies contain every field of the ROS2 message.
Each Dex3 hand body reserves 40 motor slots and writes only the press sensors
that arrived, capped at 16. Each Wuji hand body is 20 joints of position,
velocity, and effort.
"""

from dataclasses import dataclass, field
import struct
from typing import List, Tuple

MAGIC = b"G1TP"
VERSION = 1

LOW_MOTOR_COUNT = 35
HAND_JOINT_CAPACITY = 40
HAND_PRESS_CAPACITY = 16
WIRELESS_REMOTE_LEN = 40

TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_ODOM = "rt/odommodestate"
TOPIC_LEFT_HAND = "rt/dex3/left/state"
TOPIC_RIGHT_HAND = "rt/dex3/right/state"
WUJI_JOINTS = 20
TOPIC_WUJI_LEFT = "rt/wuji/left/state"
TOPIC_WUJI_RIGHT = "rt/wuji/right/state"
UDP_TOPICS = (
    TOPIC_LOWSTATE,
    TOPIC_ODOM,
    TOPIC_LEFT_HAND,
    TOPIC_RIGHT_HAND,
    TOPIC_WUJI_LEFT,
    TOPIC_WUJI_RIGHT,
)

_MOTOR_FMT = "<B4f2hf2II4I"
_MOTOR_SIZE = struct.calcsize(_MOTOR_FMT)  # 53
_IMU_HG_FMT = "<4f3f3f3fh"
_IMU_HG_SIZE = struct.calcsize(_IMU_HG_FMT)  # 54
_IMU_GO_FMT = "<4f3f3f3fb"
_IMU_GO_SIZE = struct.calcsize(_IMU_GO_FMT)  # 53
_PRESS_FMT = "<12f12f"
_PRESS_SIZE = struct.calcsize(_PRESS_FMT)  # 96
_ZERO_MOTOR = b"\x00" * _MOTOR_SIZE
_WUJI_STRUCT = struct.Struct("<HQ" + "3f" * WUJI_JOINTS)


def _floats(values, count: int) -> List[float]:
    out = [float(value) for value in list(values)[:count]]
    if len(out) < count:
        out.extend([0.0] * (count - len(out)))
    return out


def _ints(values, count: int) -> List[int]:
    out = [int(value) for value in list(values)[:count]]
    if len(out) < count:
        out.extend([0] * (count - len(out)))
    return out


@dataclass
class MotorState:
    mode: int = 0
    q: float = 0.0
    dq: float = 0.0
    ddq: float = 0.0
    tau_est: float = 0.0
    temperature: List[int] = field(default_factory=lambda: [0, 0])
    vol: float = 0.0
    sensor: List[int] = field(default_factory=lambda: [0, 0])
    motorstate: int = 0
    reserve: List[int] = field(default_factory=lambda: [0, 0, 0, 0])


@dataclass
class ImuState:
    quaternion: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    gyroscope: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    accelerometer: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rpy: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    temperature: int = 0


@dataclass
class PressSensorState:
    pressure: List[float] = field(default_factory=lambda: [0.0] * 12)
    temperature: List[float] = field(default_factory=lambda: [0.0] * 12)


@dataclass
class LowState:
    version: List[int] = field(default_factory=lambda: [0, 0])
    mode_pr: int = 0
    mode_machine: int = 0
    tick: int = 0
    imu_state: ImuState = field(default_factory=ImuState)
    motor_state: List[MotorState] = field(
        default_factory=lambda: [MotorState() for _ in range(LOW_MOTOR_COUNT)]
    )
    wireless_remote: List[int] = field(default_factory=lambda: [0] * WIRELESS_REMOTE_LEN)
    reserve: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    crc: int = 0


@dataclass
class TimeSpec:
    sec: int = 0
    nanosec: int = 0


@dataclass
class SportModeState:
    stamp: TimeSpec = field(default_factory=TimeSpec)
    error_code: int = 0
    imu_state: ImuState = field(default_factory=ImuState)
    mode: int = 0
    progress: float = 0.0
    gait_type: int = 0
    foot_raise_height: float = 0.0
    position: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    body_height: float = 0.0
    velocity: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    yaw_speed: float = 0.0
    range_obstacle: List[float] = field(default_factory=lambda: [0.0] * 4)
    foot_force: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    foot_position_body: List[float] = field(default_factory=lambda: [0.0] * 12)
    foot_speed_body: List[float] = field(default_factory=lambda: [0.0] * 12)


@dataclass
class WujiHandState:
    timestamp_us: int = 0
    position: List[float] = field(default_factory=lambda: [0.0] * WUJI_JOINTS)
    velocity: List[float] = field(default_factory=lambda: [0.0] * WUJI_JOINTS)
    effort: List[float] = field(default_factory=lambda: [0.0] * WUJI_JOINTS)


@dataclass
class HandState:
    motor_state: List[MotorState] = field(default_factory=list)
    press_sensor_state: List[PressSensorState] = field(default_factory=list)
    imu_state: ImuState = field(default_factory=ImuState)
    power_v: float = 0.0
    power_a: float = 0.0
    system_v: float = 0.0
    device_v: float = 0.0
    error: List[int] = field(default_factory=lambda: [0, 0])
    reserve: List[int] = field(default_factory=lambda: [0, 0])


def _pack_motor(motor) -> bytes:
    temperature = _ints(getattr(motor, "temperature", [0, 0]), 2)
    sensor = _ints(getattr(motor, "sensor", [0, 0]), 2)
    reserve = _ints(getattr(motor, "reserve", [0, 0, 0, 0]), 4)
    return struct.pack(
        _MOTOR_FMT,
        int(motor.mode) & 0xFF,
        float(motor.q),
        float(motor.dq),
        float(motor.ddq),
        float(motor.tau_est),
        temperature[0],
        temperature[1],
        float(motor.vol),
        sensor[0],
        sensor[1],
        int(motor.motorstate),
        *reserve,
    )


def _unpack_motor(data: bytes, offset: int) -> Tuple[MotorState, int]:
    fields = struct.unpack_from(_MOTOR_FMT, data, offset)
    motor = MotorState(
        mode=fields[0],
        q=fields[1],
        dq=fields[2],
        ddq=fields[3],
        tau_est=fields[4],
        temperature=[fields[5], fields[6]],
        vol=fields[7],
        sensor=[fields[8], fields[9]],
        motorstate=fields[10],
        reserve=list(fields[11:15]),
    )
    return motor, offset + _MOTOR_SIZE


def _pack_imu(imu, fmt: str) -> bytes:
    return struct.pack(
        fmt,
        *_floats(imu.quaternion, 4),
        *_floats(imu.gyroscope, 3),
        *_floats(imu.accelerometer, 3),
        *_floats(imu.rpy, 3),
        int(imu.temperature),
    )


def _unpack_imu(data: bytes, offset: int, fmt: str, size: int) -> Tuple[ImuState, int]:
    fields = struct.unpack_from(fmt, data, offset)
    imu = ImuState(
        quaternion=list(fields[0:4]),
        gyroscope=list(fields[4:7]),
        accelerometer=list(fields[7:10]),
        rpy=list(fields[10:13]),
        temperature=fields[13],
    )
    return imu, offset + size


def _pack_press(sensor) -> bytes:
    return struct.pack(
        _PRESS_FMT,
        *_floats(sensor.pressure, 12),
        *_floats(sensor.temperature, 12),
    )


def _unpack_press(data: bytes, offset: int) -> Tuple[PressSensorState, int]:
    fields = struct.unpack_from(_PRESS_FMT, data, offset)
    sensor = PressSensorState(
        pressure=list(fields[0:12]),
        temperature=list(fields[12:24]),
    )
    return sensor, offset + _PRESS_SIZE


def pack_lowstate(msg) -> bytes:
    motors = list(msg.motor_state)
    body = struct.pack(
        "<2IBBI",
        *_ints(msg.version, 2),
        int(msg.mode_pr) & 0xFF,
        int(msg.mode_machine) & 0xFF,
        int(msg.tick),
    )
    body += _pack_imu(msg.imu_state, _IMU_HG_FMT)
    for index in range(LOW_MOTOR_COUNT):
        if index < len(motors):
            body += _pack_motor(motors[index])
        else:
            body += _ZERO_MOTOR
    remote = _ints(msg.wireless_remote, WIRELESS_REMOTE_LEN)
    body += struct.pack("<40B4II", *remote, *_ints(msg.reserve, 4), int(msg.crc))
    return body


def unpack_lowstate(data: bytes, offset: int = 0) -> Tuple[LowState, int]:
    version0, version1, mode_pr, mode_machine, tick = struct.unpack_from(
        "<2IBBI", data, offset
    )
    offset += struct.calcsize("<2IBBI")
    imu, offset = _unpack_imu(data, offset, _IMU_HG_FMT, _IMU_HG_SIZE)
    motors = []
    for _ in range(LOW_MOTOR_COUNT):
        motor, offset = _unpack_motor(data, offset)
        motors.append(motor)
    tail = struct.unpack_from("<40B4II", data, offset)
    offset += struct.calcsize("<40B4II")
    state = LowState(
        version=[version0, version1],
        mode_pr=mode_pr,
        mode_machine=mode_machine,
        tick=tick,
        imu_state=imu,
        motor_state=motors,
        wireless_remote=list(tail[:40]),
        reserve=list(tail[40:44]),
        crc=tail[44],
    )
    return state, offset


def pack_sport_mode_state(msg) -> bytes:
    stamp = msg.stamp
    nanosec = getattr(stamp, "nanosec", getattr(stamp, "nsec", 0))
    body = struct.pack(
        "<iII",
        int(getattr(stamp, "sec", 0)),
        int(nanosec),
        int(msg.error_code),
    )
    body += _pack_imu(msg.imu_state, _IMU_GO_FMT)
    body += struct.pack(
        "<BfBf3ff3ff4f4h12f12f",
        int(msg.mode) & 0xFF,
        float(msg.progress),
        int(msg.gait_type) & 0xFF,
        float(msg.foot_raise_height),
        *_floats(msg.position, 3),
        float(msg.body_height),
        *_floats(msg.velocity, 3),
        float(msg.yaw_speed),
        *_floats(msg.range_obstacle, 4),
        *_ints(msg.foot_force, 4),
        *_floats(msg.foot_position_body, 12),
        *_floats(msg.foot_speed_body, 12),
    )
    return body


def unpack_sport_mode_state(data: bytes, offset: int = 0) -> Tuple[SportModeState, int]:
    sec, nanosec, error_code = struct.unpack_from("<iII", data, offset)
    offset += struct.calcsize("<iII")
    imu, offset = _unpack_imu(data, offset, _IMU_GO_FMT, _IMU_GO_SIZE)
    fields = struct.unpack_from("<BfBf3ff3ff4f4h12f12f", data, offset)
    offset += struct.calcsize("<BfBf3ff3ff4f4h12f12f")
    state = SportModeState(
        stamp=TimeSpec(sec=sec, nanosec=nanosec),
        error_code=error_code,
        imu_state=imu,
        mode=fields[0],
        progress=fields[1],
        gait_type=fields[2],
        foot_raise_height=fields[3],
        position=list(fields[4:7]),
        body_height=fields[7],
        velocity=list(fields[8:11]),
        yaw_speed=fields[11],
        range_obstacle=list(fields[12:16]),
        foot_force=list(fields[16:20]),
        foot_position_body=list(fields[20:32]),
        foot_speed_body=list(fields[32:44]),
    )
    return state, offset


def pack_hand_state(msg) -> bytes:
    motors = list(msg.motor_state)
    presses = list(msg.press_sensor_state)
    joint_count = min(len(motors), HAND_JOINT_CAPACITY)
    press_count = min(len(presses), HAND_PRESS_CAPACITY)
    body = struct.pack("<HH", joint_count, press_count)
    for index in range(HAND_JOINT_CAPACITY):
        if index < joint_count:
            body += _pack_motor(motors[index])
        else:
            body += _ZERO_MOTOR
    for index in range(press_count):
        body += _pack_press(presses[index])
    body += _pack_imu(msg.imu_state, _IMU_HG_FMT)
    body += struct.pack(
        "<4f2I2I",
        float(msg.power_v),
        float(msg.power_a),
        float(msg.system_v),
        float(msg.device_v),
        *_ints(msg.error, 2),
        *_ints(msg.reserve, 2),
    )
    return body


def unpack_hand_state(data: bytes, offset: int = 0) -> Tuple[HandState, int]:
    joint_count, press_count = struct.unpack_from("<HH", data, offset)
    offset += 4
    if joint_count > HAND_JOINT_CAPACITY or press_count > HAND_PRESS_CAPACITY:
        raise ValueError(
            f"hand counts exceed capacity: joints={joint_count} press={press_count}"
        )
    motors = []
    for index in range(HAND_JOINT_CAPACITY):
        motor, offset = _unpack_motor(data, offset)
        if index < joint_count:
            motors.append(motor)
    presses = []
    for _ in range(press_count):
        sensor, offset = _unpack_press(data, offset)
        presses.append(sensor)
    imu, offset = _unpack_imu(data, offset, _IMU_HG_FMT, _IMU_HG_SIZE)
    tail = struct.unpack_from("<4f2I2I", data, offset)
    offset += struct.calcsize("<4f2I2I")
    state = HandState(
        motor_state=motors,
        press_sensor_state=presses,
        imu_state=imu,
        power_v=tail[0],
        power_a=tail[1],
        system_v=tail[2],
        device_v=tail[3],
        error=list(tail[4:6]),
        reserve=list(tail[6:8]),
    )
    return state, offset


def pack_wuji_state(msg) -> bytes:
    """Pack 20 joints. Missing joints are already zero in the cached sample."""
    position = _floats(msg.position, WUJI_JOINTS)
    velocity = _floats(msg.velocity, WUJI_JOINTS)
    effort = _floats(msg.effort, WUJI_JOINTS)
    joints = [value for triple in zip(position, velocity, effort) for value in triple]
    return _WUJI_STRUCT.pack(
        WUJI_JOINTS, int(msg.timestamp_us) & 0xFFFFFFFFFFFFFFFF, *joints
    )


def unpack_wuji_state(data: bytes, offset: int = 0) -> Tuple[WujiHandState, int]:
    joint_count, timestamp_us = struct.unpack_from("<HQ", data, offset)
    offset += struct.calcsize("<HQ")
    if joint_count != WUJI_JOINTS:
        raise ValueError("wuji joint count {}: expected {}".format(joint_count, WUJI_JOINTS))
    position = []
    velocity = []
    effort = []
    for _ in range(WUJI_JOINTS):
        pose, speed, torque = struct.unpack_from("<3f", data, offset)
        offset += struct.calcsize("<3f")
        position.append(pose)
        velocity.append(speed)
        effort.append(torque)
    state = WujiHandState(
        timestamp_us=timestamp_us,
        position=position,
        velocity=velocity,
        effort=effort,
    )
    return state, offset


_PACKERS = {
    TOPIC_LOWSTATE: pack_lowstate,
    TOPIC_ODOM: pack_sport_mode_state,
    TOPIC_LEFT_HAND: pack_hand_state,
    TOPIC_RIGHT_HAND: pack_hand_state,
    TOPIC_WUJI_LEFT: pack_wuji_state,
    TOPIC_WUJI_RIGHT: pack_wuji_state,
}
_UNPACKERS = {
    TOPIC_LOWSTATE: unpack_lowstate,
    TOPIC_ODOM: unpack_sport_mode_state,
    TOPIC_LEFT_HAND: unpack_hand_state,
    TOPIC_RIGHT_HAND: unpack_hand_state,
    TOPIC_WUJI_LEFT: unpack_wuji_state,
    TOPIC_WUJI_RIGHT: unpack_wuji_state,
}


def pack_datagram(topic: str, msg, sequence: int) -> bytes:
    """Pack one topic into a single UDP datagram."""
    packer = _PACKERS.get(topic)
    if packer is None:
        raise ValueError(f"Unknown topic: {topic}")
    topic_bytes = topic.encode("utf-8")
    if len(topic_bytes) > 65535:
        raise ValueError(f"Topic name is too long: {topic}")
    header = struct.pack("<4sHH", MAGIC, VERSION, len(topic_bytes))
    header += topic_bytes
    header += struct.pack("<I", int(sequence) & 0xFFFFFFFF)
    return header + packer(msg)


def unpack_datagram(data: bytes) -> Tuple[str, int, object]:
    """Return (topic, sequence, message) from one datagram."""
    if len(data) < 12 or data[:4] != MAGIC:
        raise ValueError("UDP datagram magic mismatch")
    version, topic_len = struct.unpack_from("<HH", data, 4)
    if version != VERSION:
        raise ValueError(f"Unsupported UDP packet version: {version}")
    topic_end = 8 + topic_len
    if len(data) < topic_end + 4:
        raise ValueError("UDP datagram truncated before payload")
    topic = data[8:topic_end].decode("utf-8")
    sequence = struct.unpack_from("<I", data, topic_end)[0]
    unpacker = _UNPACKERS.get(topic)
    if unpacker is None:
        raise ValueError(f"Unknown topic: {topic}")
    message, offset = unpacker(data, topic_end + 4)
    if offset != len(data):
        raise ValueError(
            f"UDP payload size mismatch for {topic}: consumed {offset}, got {len(data)}"
        )
    return topic, sequence, message


def check_roundtrip() -> None:
    """Pack and unpack synthetic messages, including the 40-joint cap."""
    low = LowState(
        version=[1, 2],
        mode_pr=3,
        mode_machine=4,
        tick=123456,
        imu_state=ImuState(
            quaternion=[1.0, 0.0, 0.0, 0.0],
            gyroscope=[0.25, 0.5, 0.75],
            accelerometer=[0.0, 0.0, 9.5],
            rpy=[0.125, 0.25, 0.5],
            temperature=36,
        ),
        wireless_remote=[index for index in range(WIRELESS_REMOTE_LEN)],
        reserve=[9, 8, 7, 6],
        crc=0x11,
    )
    low.motor_state[34] = MotorState(mode=2, q=1.5, dq=-0.25, tau_est=3.5, temperature=[40, 41], vol=48.0, sensor=[1, 2], motorstate=7, reserve=[3, 4, 5, 6])
    topic, sequence, restored = unpack_datagram(pack_datagram(TOPIC_LOWSTATE, low, 9))
    if topic != TOPIC_LOWSTATE or sequence != 9:
        raise AssertionError("lowstate header mismatch")
    if len(pack_lowstate(low)) != 1983:
        raise AssertionError(f"lowstate size {len(pack_lowstate(low))}")
    if restored.tick != 123456 or restored.motor_state[34].q != 1.5:
        raise AssertionError("lowstate field mismatch")
    if restored.wireless_remote[39] != 39 or restored.crc != 0x11:
        raise AssertionError("lowstate tail mismatch")

    odom = SportModeState(
        stamp=TimeSpec(sec=10, nanosec=20),
        error_code=0,
        imu_state=ImuState(quaternion=[1.0, 0.0, 0.0, 0.0], temperature=21),
        mode=1,
        progress=0.5,
        gait_type=2,
        foot_raise_height=0.25,
        position=[1.0, 2.0, 0.75],
        body_height=0.75,
        velocity=[0.125, 0.0, 0.0],
        yaw_speed=0.25,
        range_obstacle=[1.0, 2.0, 3.0, 4.0],
        foot_force=[11, 12, 13, 14],
        foot_position_body=[float(index) for index in range(12)],
        foot_speed_body=[float(index + 20) for index in range(12)],
    )
    if len(pack_sport_mode_state(odom)) != 227:
        raise AssertionError(f"odom size {len(pack_sport_mode_state(odom))}")
    _, _, restored_odom = unpack_datagram(pack_datagram(TOPIC_ODOM, odom, 3))
    if restored_odom.stamp.sec != 10 or restored_odom.position[2] != 0.75:
        raise AssertionError("odom field mismatch")
    if list(restored_odom.foot_force) != [11, 12, 13, 14]:
        raise AssertionError("odom foot_force mismatch")

    overflow = HandState(
        motor_state=[MotorState(q=float(index + 1)) for index in range(45)],
        press_sensor_state=[
            PressSensorState(pressure=[float(index)] * 12, temperature=[1.0] * 12)
            for index in range(20)
        ],
        imu_state=ImuState(temperature=30),
        power_v=12.5,
        error=[1, 2],
        reserve=[3, 4],
    )
    _, _, restored_hand = unpack_datagram(pack_datagram(TOPIC_LEFT_HAND, overflow, 1))
    if len(restored_hand.motor_state) != HAND_JOINT_CAPACITY:
        raise AssertionError("hand joint cap was not applied")
    if restored_hand.motor_state[39].q != 40.0 or restored_hand.motor_state[0].q != 1.0:
        raise AssertionError("hand joint values mismatch")
    if len(restored_hand.press_sensor_state) != HAND_PRESS_CAPACITY:
        raise AssertionError("hand press cap was not applied")
    if restored_hand.power_v != 12.5 or restored_hand.reserve != [3, 4]:
        raise AssertionError("hand tail mismatch")

    short = HandState(motor_state=[MotorState(q=0.5), MotorState(q=1.5), MotorState(q=2.5)])
    _, _, restored_short = unpack_datagram(pack_datagram(TOPIC_RIGHT_HAND, short, 4))
    if len(restored_short.motor_state) != 3 or restored_short.motor_state[2].q != 2.5:
        raise AssertionError("short hand was padded into the returned message")

    wuji = WujiHandState(timestamp_us=123456789)
    wuji.position[0] = 0.5
    wuji.position[19] = -1.25
    wuji.velocity[3] = 0.25
    wuji.effort[7] = 1.5
    if len(pack_wuji_state(wuji)) != 250:
        raise AssertionError("wuji size {}".format(len(pack_wuji_state(wuji))))
    topic, sequence, restored_wuji = unpack_datagram(pack_datagram(TOPIC_WUJI_LEFT, wuji, 5))
    if topic != TOPIC_WUJI_LEFT or sequence != 5:
        raise AssertionError("wuji header mismatch")
    if restored_wuji.timestamp_us != 123456789 or restored_wuji.position[19] != -1.25:
        raise AssertionError("wuji field mismatch")
    if restored_wuji.position[0] != 0.5 or restored_wuji.velocity[3] != 0.25:
        raise AssertionError("wuji joint mismatch")
    if restored_wuji.effort[7] != 1.5 or restored_wuji.effort[0] != 0.0:
        raise AssertionError("wuji effort mismatch")
    _, right_sequence, _right = unpack_datagram(pack_datagram(TOPIC_WUJI_RIGHT, wuji, 6))
    if right_sequence != 6:
        raise AssertionError("wuji right sequence mismatch")
    bad_topic = TOPIC_WUJI_LEFT.encode("utf-8")
    bad = struct.pack("<4sHH", MAGIC, VERSION, len(bad_topic)) + bad_topic
    bad += struct.pack("<IHQ", 1, 19, 0) + (b"\x00" * (19 * 12))
    try:
        unpack_datagram(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("wuji joint count was not checked")
    print("packet roundtrip ok")


if __name__ == "__main__":
    check_roundtrip()
