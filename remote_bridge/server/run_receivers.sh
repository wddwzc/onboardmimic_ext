#!/usr/bin/env bash
# Open the image receiver and the UDP receiver, each in its own terminal.
# The image window starts first and brings up the remote-bridge container.
# The UDP window opens once that container is running.
#
#   bash run_receivers.sh
#   bash run_receivers.sh --stop
#
# --stop closes those two receiver processes and their log windows.
# The remote-bridge container keeps running.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
image="$here/run_image_reciever_docker.sh"
udp="$here/run_udp_receiver_docker.sh"
saw_image=0
saw_udp=0

usage() {
    echo "usage: bash run_receivers.sh [--stop]" >&2
}

note_receiver_cmd() {
    local cmd="$1"
    if [[ "$cmd" == *run_image_reciever.py* || "$cmd" == *run_image_reciever_docker.sh* ]]; then
        saw_image=1
    fi
    if [[ "$cmd" == *udp_receiver.py* || "$cmd" == *run_udp_receiver_docker.sh* ]]; then
        saw_udp=1
    fi
}

# Log-window shells and the docker exec clients that own the two receivers.
signal_host_receivers() {
    local sig="$1"
    local piddir pid cmd
    for piddir in /proc/[0-9]*; do
        [[ -d "$piddir" ]] || continue
        pid="${piddir#/proc/}"
        [[ "$pid" == "$$" || "$pid" == "${PPID:-}" ]] && continue
        if ! cmd="$(tr '\0' ' ' <"$piddir/cmdline" 2>/dev/null)"; then
            continue
        fi
        # Match the docker exec client, or the log-window shell that launched it.
        # A bare path to the script is not enough, so an editor is left alone.
        if [[ "$cmd" == *docker* && ( "$cmd" == *server/run_image_reciever.py* || "$cmd" == *server/udp_receiver.py* ) ]]; then
            :
        elif [[ "$cmd" == *bash* && ( "$cmd" == *run_image_reciever_docker.sh* || "$cmd" == *run_udp_receiver_docker.sh* ) ]]; then
            :
        else
            continue
        fi
        note_receiver_cmd "$cmd"
        kill "-$sig" "$pid" 2>/dev/null || true
    done
}

# python3 inside remote-bridge. The image does not ship pkill.
signal_container_receivers() {
    local sig="$1"
    local kinds
    if ! docker container inspect -f '{{.State.Running}}' remote-bridge 2>/dev/null | grep -qx true; then
        return 0
    fi
    kinds="$(docker exec -i remote-bridge python3 -u - "$sig" <<'PY'
import os
import signal
import sys

sig = getattr(signal, "SIG" + sys.argv[1])
needles = (
    ("server/run_image_reciever.py", "image"),
    ("server/udp_receiver.py", "udp"),
)
me = os.getpid()
kinds = []
for name in os.listdir("/proc"):
    if not name.isdigit():
        continue
    pid = int(name)
    if pid == me:
        continue
    try:
        raw = open("/proc/%s/cmdline" % name, "rb").read()
    except OSError:
        continue
    text = raw.replace(b"\0", b" ").decode("utf-8", "replace")
    if "python" not in text:
        continue
    for needle, kind in needles:
        if needle not in text:
            continue
        try:
            os.kill(pid, sig)
        except OSError:
            pass
        if kind not in kinds:
            kinds.append(kind)
print(" ".join(kinds))
PY
)" || true
    if [[ "$kinds" == *image* ]]; then
        saw_image=1
    fi
    if [[ "$kinds" == *udp* ]]; then
        saw_udp=1
    fi
}

stop_receivers() {
    signal_host_receivers TERM
    signal_container_receivers TERM
    sleep 0.5
    signal_host_receivers KILL
    signal_container_receivers KILL
    if ((saw_image == 0 && saw_udp == 0)); then
        echo "image receiver and udp receiver are not running"
        return 0
    fi
    if ((saw_image)); then
        echo "stopped image receiver"
    fi
    if ((saw_udp)); then
        echo "stopped udp receiver"
    fi
}

if [[ "${1:-}" == "--stop" ]]; then
    [[ $# -eq 1 ]] || { usage; exit 2; }
    stop_receivers
    exit 0
fi
[[ $# -eq 0 ]] || { usage; exit 2; }

# A gnome-terminal caller would otherwise open these as tabs of itself.
unset GNOME_TERMINAL_SCREEN GNOME_TERMINAL_SERVICE

if [[ -z "${DISPLAY:-}" ]]; then
    for sock in /tmp/.X11-unix/X*; do
        num="${sock##*/X}"
        if [[ "$num" =~ ^[0-9]+$ ]]; then
            DISPLAY=":$num"
            break
        fi
    done
    export DISPLAY="${DISPLAY:-:1}"
fi

for script in "$image" "$udp"; do
    if [[ ! -f "$script" ]]; then
        echo "missing $script" >&2
        exit 1
    fi
done

open_term() {
    local title="$1"
    local script="$2"
    shift 2
    # The receiver scripts exec docker, so this shell is the parent. It stays
    # open after they exit and keeps the log on screen.
    local cmd
    cmd="$(printf '%q' "$script")"
    local arg
    for arg in "$@"; do
        cmd+=" $(printf '%q' "$arg")"
    done
    local inner
    inner="$(printf 'cd %q && %s; status=$?; echo; echo "[%s] exited $status"; exec bash' \
        "$here" "$cmd" "$title")"
    if command -v gnome-terminal >/dev/null 2>&1; then
        setsid gnome-terminal --window --title="$title" -- bash -lc "$inner" \
            </dev/null >/dev/null 2>&1 &
    elif command -v xterm >/dev/null 2>&1; then
        setsid xterm -T "$title" -e bash -lc "$inner" \
            </dev/null >/dev/null 2>&1 &
    else
        echo "Need gnome-terminal or xterm to open a log window." >&2
        exit 1
    fi
}

wait_container() {
    local deadline=$((SECONDS + 180))
    while (( SECONDS < deadline )); do
        if docker container inspect -f '{{.State.Running}}' remote-bridge 2>/dev/null | grep -qx true; then
            return 0
        fi
        sleep 0.5
    done
    echo "remote-bridge is not running yet; opening the UDP receiver anyway." >&2
}

open_term "image receiver" "$image" --show_ego_view
wait_container
open_term "udp receiver" "$udp"
echo "opened image receiver and udp receiver"
