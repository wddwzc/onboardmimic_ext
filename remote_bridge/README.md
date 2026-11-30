# remote_bridge PC 端 Docker

这套镜像在 PC 上运行图像接收和 UDP 状态接收。基础系统是 Ubuntu 22.04、Python 3.10。依赖写在 [docker/requirements-docker.txt](docker/requirements-docker.txt)：`numpy` 1.26.4、`opencv-python`、`pyzmq`、`PyYAML`、`msgpack`、`msgpack-numpy`、`cyclonedds` 0.10.2。镜像另外安装仓库里的 `unitree_sdk2py`，用来把里程计重发成 DDS。

镜像里带有 [server](server) 下的接收脚本，以及 [robot/packet.py](robot/packet.py)，还有 `gear_sonic` 相机模块里图像接收实际用到的三个文件。不包含 ROS 2。[robot/bridge.py](robot/bridge.py)、[robot/camera.py](robot/camera.py) 以及 [robot/env.bash](robot/env.bash) 仍属于 G1，不由这个容器启动。

容器使用宿主机网络。UDP `5556`、`5562`，ZMQ `5559`、`5558`、`5557`，以及 DDS 都直接使用宿主机网卡。本机的 compose 会挂载当前目录和仓库里的 `gear_sonic`，改脚本后不用重新构建。

Psi0 client 不用改。它自己连接下面三个入口：

- 相机 REP `tcp://127.0.0.1:5558`，请求一次回三段：原始 BGR JPEG、8×8 黑红外 JPEG、480×640 的 uint16 零深度
- 关节 PUB `tcp://127.0.0.1:5557`，话题前缀 `g1_debug` 后面直接接 msgpack，键是 `body_q_measured`（29）、`left_hand_q`（7）、`right_hand_q`（7）
- DDS 话题 `rt/odommodestate`，域 0，内容是机器人原始位姿

启动 client 时加上 `--camera-address tcp://127.0.0.1:5558`。client 设置了 `PSI_DDS_INTERFACE` 时，UDP 接收要用同一个网卡：`--dds-interface <网卡名>`。

## 构建

在仓库根目录执行：

```bash
docker build -f compare/remote_bridge/docker/Dockerfile -t remote-bridge:latest .
```

也可以用 compose 构建。构建上下文同样是仓库根目录：

```bash
docker compose -f compare/remote_bridge/docker/docker-compose.yml build
```

[docker/Dockerfile.dockerignore](docker/Dockerfile.dockerignore) 只放行 `server` 目录的 Python 文件、`robot/packet.py`、依赖清单、`gear_sonic` 相机模块的三个文件，以及 `external_dependencies/unitree_sdk2_python`。第一次构建要下载 OpenCV 等包，时间会比较长。

## 运行

`server` 里的两个脚本都会先构建并启动名为 `remote-bridge` 的容器，然后进入容器运行对应程序。Ctrl+C 停掉的是容器里的接收进程，容器本身继续留着。

图像接收。没写 `--robot-host` 时使用 `ROBOT_HOST`，未设置则为 `192.168.31.115`。控制端口 5555、UDP 5556、发布端口 5559 使用 `run_image_reciever.py` 的默认值，与 [robot/bridge_config.json](robot/bridge_config.json) 里的相机端口一致。其余参数原样转发。

```bash
bash compare/remote_bridge/server/run_image_reciever_docker.sh
ROBOT_HOST=192.168.31.115 bash compare/remote_bridge/server/run_image_reciever_docker.sh --udp-port 5556
```

UDP 状态接收。默认监听 `0.0.0.0:5562`，对应配置里的 `bridge.udp_port`。

```bash
bash compare/remote_bridge/server/run_udp_receiver_docker.sh
bash compare/remote_bridge/server/run_udp_receiver_docker.sh --udp-port 5562
```

也可以手动进入已经启动的容器：

```bash
docker compose -f compare/remote_bridge/docker/docker-compose.yml up -d
docker exec -it remote-bridge python3 -u server/run_image_reciever.py --robot-host 192.168.31.115
docker exec -it remote-bridge python3 -u server/udp_receiver.py
```

停止并删除容器：

```bash
docker compose -f compare/remote_bridge/docker/docker-compose.yml down
```

`--show_ego_view` 会在宿主机上打开窗口。启动脚本会把 `DISPLAY` 和 X11 套接字传进容器。

## 迁移

镜像本身包含依赖和脚本，换机器时可以不带仓库直接运行：

```bash
docker save remote-bridge:latest | gzip > remote-bridge.tar.gz
docker load < remote-bridge.tar.gz
docker run --rm -it --network host remote-bridge:latest python3 -u server/udp_receiver.py
docker run --rm -it --network host remote-bridge:latest \
  python3 -u server/run_image_reciever.py --robot-host 192.168.31.115
```

在新机器上有仓库时，也可以按上面的构建命令重新构建。
