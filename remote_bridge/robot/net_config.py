#!/usr/bin/env python3
"""Read bridge_config.json and print shell assignments for the launch scripts.

    eval "$(python3 net_config.py --side pc)"
    eval "$(python3 net_config.py --side robot --config other.json)"

--side pc warns on stderr when network.pc_ip is not on network.pc_interface
of this machine; --side robot does the same for robot_ip / robot_interface.
Stays compatible with the G1's Python 3.8.
"""

import argparse
import ipaddress
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "bridge_config.json"

DEFAULTS = {
    "network": {
        "pc_interface": "",
        "pc_ip": "",
        "robot_interface": "",
        "robot_ip": "",
        "robot_user": "unitree",
        "robot_dir": "/home/unitree/Projects/OnboardMimic/remote_bridge",
    },
    "bridge": {
        "state_port": 5560,
        "cmd_port": 5561,
        "udp_port": 5562,
        "lowstate_udp_port": 5563,
        "enable_wuji": False,
        "wuji_cmd_port": 5573,
    },
    "camera": {"port": 5555, "udp_port": 5556},
}

_IFACE = re.compile(r"^[A-Za-z0-9_.:-]{1,15}$")
_USER = re.compile(r"^[a-z_][a-z0-9_-]*$")


class ConfigError(ValueError):
    pass


def _section(data, name):
    merged = dict(DEFAULTS[name])
    value = data.get(name)
    if value is None:
        return merged
    if not isinstance(value, dict):
        raise ConfigError("{} must be an object".format(name))
    merged.update(value)
    return merged


def _port(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535:
        raise ConfigError("invalid {}: {!r}".format(name, value))
    return value


def _ipv4(name, value):
    text = str(value).strip()
    if not text:
        return ""
    try:
        return str(ipaddress.IPv4Address(text))
    except ValueError:
        raise ConfigError("invalid {}: {!r}".format(name, value))


def _iface(name, value):
    text = str(value).strip()
    if text and not _IFACE.match(text):
        raise ConfigError("invalid {}: {!r}".format(name, value))
    return text


def _flag(name, value):
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ConfigError("invalid {}: {!r}".format(name, value))
    return value


def load(path=None):
    """Return the validated settings as a flat dict of shell variable names."""
    path = Path(path) if path else DEFAULT_PATH
    data = {}
    if path.is_file():
        data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ConfigError("{} must hold a JSON object".format(path))
    network = _section(data, "network")
    bridge = _section(data, "bridge")
    camera = _section(data, "camera")

    user = str(network["robot_user"]).strip()
    if not _USER.match(user):
        raise ConfigError("invalid robot_user: {!r}".format(network["robot_user"]))
    robot_dir = str(network["robot_dir"]).strip().rstrip("/")
    if not robot_dir.startswith("/"):
        raise ConfigError("robot_dir must be an absolute path: {!r}".format(network["robot_dir"]))

    return {
        "PC_INTERFACE": _iface("pc_interface", network["pc_interface"]),
        "PC_IP": _ipv4("pc_ip", network["pc_ip"]),
        "ROBOT_INTERFACE": _iface("robot_interface", network["robot_interface"]),
        "ROBOT_IP": _ipv4("robot_ip", network["robot_ip"]),
        "ROBOT_USER": user,
        "ROBOT_DIR": robot_dir,
        "STATE_PORT": _port("state_port", bridge["state_port"]),
        "CMD_PORT": _port("cmd_port", bridge["cmd_port"]),
        "UDP_PORT": _port("udp_port", bridge["udp_port"]),
        "LOWSTATE_UDP_PORT": _port("lowstate_udp_port", bridge["lowstate_udp_port"]),
        "WUJI_ENABLED": 1 if _flag("enable_wuji", bridge.get("enable_wuji")) else 0,
        "WUJI_CMD_PORT": _port("wuji_cmd_port", bridge["wuji_cmd_port"]),
        "CAMERA_PORT": _port("camera.port", camera["port"]),
        "CAMERA_UDP_PORT": _port("camera.udp_port", camera["udp_port"]),
    }


def _interface_ipv4(interface):
    """Addresses on interface, or None when `ip` cannot report it."""
    try:
        out = subprocess.run(
            ["ip", "-o", "-4", "addr", "show", "dev", interface],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    found = []
    for line in out.splitlines():
        fields = line.split()
        if "inet" in fields:
            found.append(fields[fields.index("inet") + 1].split("/")[0])
    return found


def warn_if_unassigned(interface, ip, label):
    if not interface or not ip:
        return
    found = _interface_ipv4(interface)
    if found is None:
        print("[net_config] WARN: {} interface {} not found".format(label, interface), file=sys.stderr)
    elif ip not in found:
        print(
            "[net_config] WARN: {} ip {} is not on {} (has {})".format(
                label, ip, interface, ", ".join(found) or "no IPv4"
            ),
            file=sys.stderr,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_PATH))
    parser.add_argument("--side", choices=("pc", "robot"), help="check the local interface for this side")
    args = parser.parse_args(argv)
    try:
        values = load(args.config)
    except (ConfigError, ValueError) as exc:
        print("[net_config] {}: {}".format(args.config, exc), file=sys.stderr)
        return 1
    if args.side == "pc":
        warn_if_unassigned(values["PC_INTERFACE"], values["PC_IP"], "pc")
    elif args.side == "robot":
        warn_if_unassigned(values["ROBOT_INTERFACE"], values["ROBOT_IP"], "robot")
    for key, value in values.items():
        print("{}={}".format(key, shlex.quote(str(value))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
