# G1 遥操链路 topic

整条遥操链路里，真正跨到 G1 的只有身体电机、躯干 IMU、里程计、手和相机。Pico 的 `command` / `planner` / `pose` 先在工作站被 `g1_deploy_onnx_ref` 吃掉，不会原样进机器人。

## 从 G1 获取

身体闭环缺一不可的是这两条，都由运控 MCU 发。`g1_deploy` 在 `GatherRobotStateToLogger()` 里读不到就停控：

| Topic | 类型 | 用到的内容 |
|---|---|---|
| `rt/lowstate` | `LowState_`，约 500 Hz | 29 关节 `q/dq/tau_est/温度/错误码`，骨盆 IMU（四元数、角速度、加速度），`mode_machine`，手柄 40 字节 `wireless_remote` |
| `rt/secondary_imu` | `IMUState_` | 躯干 IMU 的四元数、角速度、加速度 |

里程计二选一，订不上也不会停控（释放运控服务后 `rt/lf/odommodestate` 可能没数据）。有数据时用高度 `z` 做根高度：

| 启动参数 | Topic | 谁发 |
|---|---|---|
| 默认 `--odom-source lf` | `rt/lf/odommodestate`（`SportModeState_`） | G1 自带高层里程计 |
| `--odom-source livo` | 代码里订阅的字符串是 `/LIVO2/imu_propagate`（`nav_msgs/Odometry`） | PC2 上的 FAST-LIVO |

`livo` 时雷达自己的 `/livox/lidar`、`/livox/imu`、`/aft_mapped_to_init` 只留在 PC2，工作站不用订。启动脚本注释写成 `rt/LIVO2/imu_propagate`，和 `robot_parameters.hpp` 里的订阅名差一个 `rt/` 前缀，转发时要以部署进程实际订的那个字符串为准。

手和相机按这台机器人的配置：

| 方向 | 通道 | 何时需要 |
|---|---|---|
| 订阅 | `rt/dex3/left/state`、`rt/dex3/right/state` | 装的是 Dex3。`writeOnce()` 要先看到 `HandState` 才发手指指令 |
| 订阅 | `rt/inspire_hand/state/l`、`rt/inspire_hand/state/r` | 默认 RH56 遥操。PC2 上的 `inspire_double_fixed.py` 从 Modbus 回写，策略本身不依赖它 |
| 订阅 | PC2 `tcp://<PC2>:5555`，包里的 `ego_view` | 录数据或推理。不是 DDS，身体控制不用它 |

## 发送到 G1

| Topic / 通道 | 类型 | 作用 |
|---|---|---|
| `rt/lowcmd` | `LowCmd_`，500 Hz 零阶保持 | 唯一的身体指令。29 个电机的 `mode/q/dq/kp/kd/tau`，并带回 `mode_machine` |
| `rt/dex3/left/cmd`、`rt/dex3/right/cmd` | `HandCmd_`，500 Hz | Dex3 手指。部署进程总会建这两个发布者 |
| `rt/inspire_hand/ctrl/l`、`rt/inspire_hand/ctrl/r` | Inspire `angle_set` | 默认 RH56。不是工作站直接发 DDS：PC2 的 `trigger_to_inspire_bridge.py` 订工作站 `tcp://<工作站>:5556` 上的 ZMQ 前缀 `pose`，再在机器人网段写下这两条 |

回放时手不走 `pose`，桥改订工作站 `:5557` 的 `g1_debug`，从里面的 Dex3 指令转成上面的 `ctrl`。

`rt/inspire/cmd` 是另一套 Unitree Inspire 服务约定（12 维、0 合 1 开）。默认 `--hands auto` 只有探测到 `rt/inspire/state` 才发；RH56 走的是 `rt/inspire_hand/*`，所以这条默认不会打到手上。

启动时还有一次 RPC，不是 topic：`MotionSwitcherClient.ReleaseMode()`，把官方运控服务让开，否则 `rt/lowcmd` 和它抢电机。录数据时若加了 `--g1-interface`，提示音走 `AudioClient`，同样不是 topic。

## 不要和 G1 的 topic 混在一起

这些都在工作站内部：

- `:5556` 的 `command`、`planner`、`pose`：Pico 或回放发给 deploy。只有 `pose` 会被 PC2 的手桥订走。
- `:5557` 的 `g1_debug`：deploy 把自己的状态发出去，给录包和回放手桥用，不是机器人上行。
- 仿真里的 `rt/wirelesscontroller`、`rt/odostate`：MuJoCo 桥自己发的。真机手柄在 `rt/lowstate.wireless_remote` 里。

## 落盘、Console、Psi0 的输出和下游

这三块的输出都停在工作站进程之间。真正落到机器人电机上的，只有 Psi0 client 的 token 和 Console 的 `studio_cmd`，而且都要再经过 `g1_deploy_onnx_ref`。

### run_data_exporter

| 输出 | 去哪 | 下游 |
|---|---|---|
| LeRobot 数据集（parquet、`ego_view` 视频、`info.json`） | `outputs/<dataset>/` | 离线训练。在线链路里没有进程再读它 |
| `idle` / `recording` / `need_to_save`，约 1 Hz | ZMQ PUB `tcp://127.0.0.1:5582` | Console 的录制灯。Console 要先看到这个状态，才允许再发下一次 `record` |
| `outputs/image_stats.csv` | 本地文件 | 没有下游进程 |
| 本机语音，以及 `--g1-interface` 时的 G1 TTS | 扬声器 / `AudioClient` | 操作者，不是控制环 |
| `--pico-stream` 时的左右并排 H.264 | 头显视频口 | Pico 预览。不进数据集，deploy 也不看 |

### Console

浏览器上的温度、步态、相机、录制灯只显示给人看，没有别的进程订阅 Socket.IO。会往下走的是这几路：

| 输出 | 通道 | 下游 |
|---|---|---|
| `studio_cmd`：`trigger`、`start_control`、`run_infer`、`reset_pose`、`pause`、`takeover` | PUB `127.0.0.1:5578` | `g1_deploy_onnx_ref` 的 `StudioCmdSubscriber`。它改控制状态，再写成 `rt/lowcmd` |
| `start`、`mode 1\|2\|3`、`record` | PUB `127.0.0.1:5581` | `pico_manager_thread_server.py`。`start` 进入 planner，`mode` 切流，`record` 变成 `:5556` 上 `manager_state` 的录制开关，exporter 才开始或停止落盘 |
| 启动 / 停止脚本 | `ctl_real_teleop.sh`、`ctl_real_infer.sh` | 拉起或关掉整条遥操或推理进程 |
| XRobo 启停 | `gtk-launch roboticsservice` | 本机 `RoboticsServiceProcess` 和 `RobotLinuxDemo` |

`:5579` 上的 `pause` / `takeover` 是 Pico 发给 Console 的，不是 Console 的输出。

### Psi0

Server 只对 client 回包，不发 ZMQ，也不写 DDS。

| 输出 | 内容 | 下游 |
|---|---|---|
| WebSocket `ws://0.0.0.0:8014/ws` | JSON 里的 `action`（78 维）和 `version` | 只有 `psi_rtc_sonic_client.py` |
| `GET /health` | `{"status":"ok"}` | 启动脚本用来等端口，不参与控制 |

Client 把这个动作拆开再发出去：

| 输出 | 通道 | 下游 |
|---|---|---|
| 协议 v4 的 `pose`：`token_state`（64）加 Dex3 顺序的左右手各 7 维 | PUB `localhost:5576` | `g1_deploy_onnx_ref` 的 `VlaTokenSubscriber`。新鲜 token 进入策略，最终写成 `rt/lowcmd`；手目标再写成 `rt/dex3/*/cmd`，RH56 机器人上由 PC2 的手桥转成 `rt/inspire_hand/ctrl/{l,r}` |
| 同一只 PUB 上的 `command` start/stop | 前缀 `command` | 推理模式下没有订阅者。deploy 只订这个端口的 `pose` |
| `deploy_actions_*.jsonl`，以及配套的 `.mp4` 和 `_frames.jsonl` | `$PSI0_ROOT/.psi_home/logs/` | 事后核对，没有在线消费者 |
| `--show-camera` / `--show-odom` 的窗口 | 本机显示 | 操作者 |

相机中继 `psi_camera_relay.py` 的输出是 `127.0.0.1:5558` 上的 REP：`[rgb_jpeg, dummy_ir, fake_depth]`。唯一的请求方是 Psi0 client。
