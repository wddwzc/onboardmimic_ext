#!/usr/bin/env bash
# Start the remote-bridge container, then run the image receiver inside it.
# Extra arguments are forwarded. --robot-host defaults to $ROBOT_HOST or 192.168.31.115.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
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
if docker container inspect remote-bridge >/dev/null 2>&1; then
    docker start remote-bridge >/dev/null
else
    docker compose -f "$root/docker/docker-compose.yml" up -d --build
fi

args=("$@")
has_host=0
for arg in "${args[@]+"${args[@]}"}"; do
    if [[ "$arg" == --robot-host || "$arg" == --robot-host=* ]]; then
        has_host=1
        break
    fi
done
if [[ "$has_host" -eq 0 ]]; then
    args=(--robot-host "${ROBOT_HOST:-192.168.31.115}" "${args[@]+"${args[@]}"}")
fi
show_view=0
for arg in "${args[@]+"${args[@]}"}"; do
    if [[ "$arg" == --show_ego_view ]]; then
        show_view=1
        break
    fi
done
if [[ "$show_view" -eq 1 ]]; then
    if command -v xhost >/dev/null 2>&1; then
        xhost +local:root >/dev/null || true
    fi
fi

exec docker exec -it \
    -e DISPLAY="$DISPLAY" \
    -e QT_X11_NO_MITSHM=1 \
    remote-bridge python3 -u server/run_image_reciever.py "${args[@]}"
