#!/usr/bin/env bash
# Start the remote-bridge container, then run the UDP state receiver inside it.
# Extra arguments are forwarded. The default listen address is 0.0.0.0:5562.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if docker container inspect remote-bridge >/dev/null 2>&1; then
    docker start remote-bridge >/dev/null
else
    docker compose -f "$root/docker/docker-compose.yml" up -d --build
fi

exec docker exec -it remote-bridge python3 -u server/udp_receiver.py "$@"
