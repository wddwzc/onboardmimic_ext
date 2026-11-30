# 更新记录

## 2026-11-23 bridge 接入 Wuji 双手

双手不走 ROS。`remote_bridge/hands/wuji_hand2/wuji_hand2_node.py` 换成 `driver.py`，只保留连接、读状态和发指令。手套遥操作、Retarget、推理、Studio 和节点自己的 ZMQ 收发已去掉。

驱动按 `wuji_hand2_config.json` 连接双手，地址是 `{hand_ip}:{udp_port}`。连上后核对序列号和左右手，在线关节不是 20 个则这一侧不使能。参数沿用原节点：电流限制 1.0 A，MIT `kp=5.0`、`kd=0.1`，控制周期 120 Hz。还没收到指令时按使能后的姿态持续发送。第一帧目标从当前指令姿态用 1 秒插值过去，之后直接跟踪。`JointCommand` 的速度为 0，力矩默认为 0；指令里带了有限的 `effort` 才使用。退出时断使能、关闭订阅和发布，再断开连接。

`robot/bridge.py` 负责传输。状态仍走 UDP `5562`，100 Hz，每只手一个数据报：`rt/wuji/left/state`、`rt/wuji/right/state`。载荷是小端 `joint_count=20`、`timestamp_us`，然后 20 组 `position/velocity/effort`。缺测关节沿用上一帧，没出现过的为 0。指令不进 5561，因为那个 SUB 开了 `CONFLATE`，会和 `lowcmd` 互相覆盖。Wuji 指令单独绑在 `5573`，帧格式仍是 `[topic, msgpack]`，话题是 `rt/wuji/left/cmd` 和 `rt/wuji/right/cmd`。msgpack 为 `{"position": [20 个 float]}`，可选 `effort`。长度不对或含非有限值则丢弃。

`robot/packet.py` 增加上述两个状态话题，魔数仍是 `G1TP` version 1。`robot/wire.py` 只增加指令反序列化。`server/udp_receiver.py` 能解开这两个包并计入速率，20 维关节不写入 `g1_debug` 的 7 维 `left_hand_q` / `right_hand_q`。Dex3、机体状态和 5561 上的 `lowcmd` 不变。

`start_bridge.sh` 从 `bridge_config.json` 读取 `enable_wuji` 和 `wuji_cmd_port`。连接或使能失败只关掉 Wuji，机体桥继续运行。`wuji-sdk` 2026.11.23 已装进 `remote_bridge/.venv-robot`，配置里 `enable_wuji` 为 `true`，bridge 已带 `--enable-wuji --wuji-cmd-port 5573` 启动。左右手均已使能。

## 2026-11-24 接收统计里的 teleop 改为 action_token

消息统计栏接收侧原来的 `teleop`，计的是机器人从 `5571` 转到本机部署进程的动作帧。PC 端只转发带 64 维 `token_state` 的 pose。`robot/bridge.py` 写到 `/tmp/onboardmimic-state-bridge-stats.json` 的话题名改为 `action_token`。同一条计数仍包含偶发的 command 帧。正在运行的 bridge 要重新启动后，页面才会显示新名字。

## 2026-11-30 暂存改动

121 个文件，约 +27156 / −83。按功能如下。

1. **Infer 模式。** SONIC 能力增加 `infer`。控制台桌面和手机页都有 Infer 页：进入、开始执行、暂停、重置、返回 Planner，并显示 token 频率。进入前必须是活动中的 Planner、站稳，且 token 不低于 20 Hz。进入后仍由 Planner 原地站立；开始执行才把最新 token 送进 decoder。暂停时 decoder 继续用最后一帧 token 保持平衡。频率掉到 20 Hz 以下、token 不可用，或第一条解码指令超出连续性限制，都会停执行并回到 Planner 站立。连续性上限是 1.5 rad，停止原因会带到具体关节和当前值、目标值。2 秒内控制器没有确认 Infer 或 Pose，退回 Planner，不把控制器停掉。

2. **命令字和原生控制器。** `command` 线协议在原有 `start` / `stop` / `planner` 后可选追加 `infer`、`infer_execute`、`infer_freeze`。不带这些字段时，控制器保持上一档。`ZMQManager` 解析并保存这三档。`g1_deploy_onnx_ref` 在控制循环里刷新 Infer：未执行时 Planner 继续平衡；开始执行前先做启动混合，并校验第一条 decoder 指令。状态日志和 ZMQ 输出增加 `infer_mode`、`infer_executing`、`infer_frozen`、`infer_settled`、`token_hz` 以及停止原因。

3. **外部 token。** 新增 `ZmqTokenSubscriber`，默认订阅 `tcp://127.0.0.1:5597`，话题 `token`，只要 64 维有限值，只留最新一帧，`token_hz` 是最近一秒接受的帧数。启动参数是 `--zmq-token-port`。`TokenTransitionSmoother` 在 planner 站立、实时 token、冻结 token 之间切换时，从上一拍已提交的 token 做最多 2 秒的直线插值，步长 0.0625。当前控制器用的是共享进度模式。

4. **默认策略改为 low_latency。** `ONBOARDMIMIC_SONIC_POLICY` 未设置时加载 `policy/low_latency` 的 encoder、decoder 和 observation 配置，不再默认 `policy/release`。这套观测是 SMPL 4 帧前瞻，encoder 输入 1247，decoder 994，token 仍是 64。原生侧补了 `motion_joint_positions_wrists_4frame_step1`。Orin FP32 的 TensorRT cache 清单写在 `native_cache_manifest_low_latency.json`。

5. **温度只显示，不参与安全判断。** 关节反馈带上每路电机的两路温度。控制台用背面示意图按较高的一路着色：低于 60°C、60–75°C、不低于 75°C。SoC 温度读 `/sys/class/thermal`，着色门槛是 70°C 和 85°C。读数缺失或非法时显示无数据。

6. **数据桥从控制台启停。** 首页可以选择 `realsense`、`stereo`、`stereo_left`，启动或关闭数据桥，并列出发送侧 ZMQ/UDP 频率和接收侧频率。`/config` 读写 `remote_bridge/robot/bridge_config.json`，可改状态桥端口、UDP 目标，以及相机是否随数据桥启动。急停会先停控制器再停桥。控制器已停且桥仍在跑时，可以单独断开服务；桥最后一拍是阻尼，断开后不再发电机指令。

7. **`remote_bridge/` 整目录入暂存。** 机器人侧是状态桥、相机、Wuji Hand2 驱动、打包和网络配置。PC 侧是图像接收、UDP 接收，以及 Ubuntu 22.04 的 Docker 镜像，容器走宿主机网络。`compare/` 是旧桥、旧相机和 RealSense 接收的对照副本。`remote_bridge/update_log.md` 只记录了 2026-11-20 的 `stereo_left` 低延迟取帧。

8. **控制台身份。** 桌面和手机页标题、页眉从 OnboardMimic / LambdaHumanoid 改成 D-Robotics v0.1.1，语言选择和本体、WBC 切换从页眉拿掉。`onboardmimic/console copy/` 是一份更早的控制台副本，和正在用的 `console/` 一起进了暂存区。

9. **许可证和编译记录。** 新增 `licenses/`：模型、ONNX Runtime，以及 Unitree SDK2、RapidJSON、Cyclone DDS、iceoryx。`native_build_report.json` 和 `bridge_build_report.json` 是 2026-11-09 的 aarch64 交叉编译记录，源提交 `7ec65da`，编译和 QEMU 启动探针通过，真机动作没有跑。

10. **测试。** 覆盖 Infer 进入条件、执行、暂停和掉频退回；command 可选字段；关节温度不影响 `safe()`；数据桥开关、配置校验、急停后断开桥。公开标题断言改为 `D-Robotics`。
