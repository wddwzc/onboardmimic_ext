# PC-side receiver image for compare/remote_bridge.
# Contains the Python dependencies, the remote_bridge scripts, and the three
# gear_sonic camera modules those scripts import, and unitree_sdk2py so the
# UDP receiver can republish rt/odommodestate. ROS 2 is not included;
# bridge.py and camera.py stay on the G1.
#
# Build from the repository root:
#   docker build -f compare/remote_bridge/docker/Dockerfile -t remote-bridge:latest .
#
# Move the image to another machine:
#   docker save remote-bridge:latest | gzip > remote-bridge.tar.gz
#   docker load < remote-bridge.tar.gz
#   docker run --rm -it --network host remote-bridge:latest python3 -u server/udp_receiver.py
#   docker run --rm -it --network host remote-bridge:latest \
#     python3 -u server/run_image_reciever.py --robot-host 192.168.0.233

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        libglib2.0-0 \
        libgl1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libx11-6 \
        libxcb1 \
    && rm -rf /var/lib/apt/lists/*

COPY compare/remote_bridge/docker/requirements-docker.txt /tmp/requirements-docker.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements-docker.txt \
    && rm /tmp/requirements-docker.txt

COPY external_dependencies/unitree_sdk2_python /tmp/unitree_sdk2_python
# Some SDK directories are imported as packages but ship without __init__.py.
RUN find /tmp/unitree_sdk2_python/unitree_sdk2py -type d ! -name __pycache__ \
        -exec sh -c 'test -f "$1/__init__.py" || : > "$1/__init__.py"' _ {} \; \
    && python3 -m pip install --no-cache-dir --no-deps /tmp/unitree_sdk2_python \
    && rm -rf /tmp/unitree_sdk2_python

WORKDIR /opt/remote_bridge

COPY compare/remote_bridge/robot/packet.py /opt/remote_bridge/robot/packet.py
COPY compare/remote_bridge/server/udp_receiver.py compare/remote_bridge/server/run_image_reciever.py /opt/remote_bridge/server/
COPY gear_sonic/__init__.py /opt/app/gear_sonic/__init__.py
COPY gear_sonic/camera/__init__.py /opt/app/gear_sonic/camera/__init__.py
COPY gear_sonic/camera/sensor_server.py /opt/app/gear_sonic/camera/sensor_server.py

CMD ["sleep", "infinity"]
