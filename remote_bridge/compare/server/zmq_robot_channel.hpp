/**
 * @file zmq_robot_channel.hpp
 * @brief ZMQ-based robot communication for SONIC (compatible with robot/state/bridge.py).
 *
 * This module connects SONIC to the robot through
 * robot/state/bridge.py using ZMQ state and command streams.
 *
 * Architecture:
 *   Host (SONIC C++)                      Robot (robot/state/bridge.py)
 *   ┌─────────────────────┐               ┌─────────────────────────┐
 *   │  ZmqRobotChannel    │               │  robot/state/bridge.py  │
 *   │  - SUB ← 5560 state │ ←── ZMQ ───── │  - PUB :5560 state      │
 *   │  - PUB → 5561 cmd   │ ──── ZMQ ───→ │  - SUB :5561 cmd        │
 *   │  - UDP ← 5562 state │ ←── UDP ───── │  - UDP :5562 state      │
 *   └─────────────────────┘               └─────────────────────────┘
 *
 * Message format: msgpack (see robot/state/wire.py)
 * UDP format: fixed binary (368 bytes, no serialization overhead)
 * Topics: rt/lowstate, rt/lowcmd, rt/secondary_imu, rt/dex3/{left,right}/state, rt/dex3/{left,right}/cmd
 */

 #pragma once

 #include <zmq.hpp>
 #include <msgpack.hpp>
 #include <thread>
 #include <atomic>
 #include <mutex>
 #include <functional>
 #include <iostream>
 #include <chrono>
 #include <map>
 #include <vector>
 #include <string>
 #include <cstring>
 
 // UDP socket includes
 #include <sys/socket.h>
 #include <netinet/in.h>
 #include <arpa/inet.h>
 #include <unistd.h>
 #include <fcntl.h>
 
 #include <unitree/idl/hg/LowCmd_.hpp>
 #include <unitree/idl/hg/LowState_.hpp>
 #include <unitree/idl/hg/IMUState_.hpp>
 #include <unitree/idl/hg/HandCmd_.hpp>
 
 using namespace unitree::common;
 using namespace unitree_hg::msg::dds_;
 
 // UDP State Protocol - must match Python side
 static constexpr char UDP_STATE_MAGIC[4] = {'S', 'T', 'A', 'T'};
 static constexpr int UDP_STATE_PORT = 5562;
 // Format: magic(4) + tick(4) + q[35](140) + dq[35](140) + imu_quat[4](16) + imu_gyro[3](12) + imu_accel[3](12) + sec_imu_quat[4](16) + sec_imu_gyro[3](12) + sec_imu_accel[3](12)
 static constexpr size_t UDP_STATE_SIZE = 4 + 4 + 35*4 + 35*4 + 4*4 + 3*4 + 3*4 + 4*4 + 3*4 + 3*4;  // 368 bytes
 
 #pragma pack(push, 1)
 struct UdpStatePacket {
     char magic[4];
     uint32_t tick;
     float q[35];
     float dq[35];
     float imu_quat[4];
     float imu_gyro[3];
     float imu_accel[3];
     float sec_imu_quat[4];
     float sec_imu_gyro[3];
     float sec_imu_accel[3];
 };
 #pragma pack(pop)
 static_assert(sizeof(UdpStatePacket) == UDP_STATE_SIZE, "UdpStatePacket size mismatch");
 
 /**
  * @brief ZMQ-based robot channel compatible with robot/state/bridge.py
  *
  * Provides the same interface as DDS channels but uses ZMQ for communication.
  * State and command messages follow robot/state/wire.py.
  */
 class ZmqRobotChannel {
 public:
     ZmqRobotChannel() : running_(false), state_received_(false), udp_socket_(-1), use_udp_(false) {}
 
     ~ZmqRobotChannel() {
         Stop();
     }
 
     /**
      * @brief Initialize the ZMQ connection to robot/state/bridge.py.
      * @param robot_ip Robot IP address (e.g., "127.0.0.1")
      * @param state_port Port for receiving state (default 5560, must match bridge)
      * @param cmd_port Port for sending commands (default 5561, must match bridge)
      * @param use_udp Enable UDP for low-latency state reception (default false).
      *                When true, the ZMQ thread skips lowstate (line 316-318) and
      *                expects bridge to send UDP packets to udp_port. The default
      *                robot/state/bridge.py does NOT send UDP unless launched with
      *                --udp-target <host_ip>, so leaving this true silently breaks
      *                lowstate reception ("LowState is not available"). Default is
      *                false so we always work via ZMQ — opt in to UDP explicitly.
      * @param udp_port UDP port for state (default 5562)
      */
     bool Init(const std::string& robot_ip = "127.0.0.1",
               int state_port = 5560,
               int cmd_port = 5561,
               bool use_udp = false,
               int udp_port = UDP_STATE_PORT) {
         robot_ip_ = robot_ip;
         state_port_ = state_port;
         cmd_port_ = cmd_port;
         // UDP path is permanently disabled here. The bridge (robot/state/bridge.py)
         // does not send UDP unless --udp-target is passed, so any code path that
         // depends on UDP for lowstate reception silently breaks ("LowState is not
         // available"). State reception uses ZMQ in this configuration;
         // enable UDP only when the bridge is also configured for UDP.
         (void)use_udp;
         use_udp_ = false;
         udp_port_ = udp_port;
 
         try {
             context_ = std::make_unique<zmq::context_t>(1);
 
             // State subscriber (connect to robot's PUB socket)
             state_socket_ = std::make_unique<zmq::socket_t>(*context_, zmq::socket_type::sub);
             std::string state_addr = "tcp://" + robot_ip + ":" + std::to_string(state_port);
             state_socket_->connect(state_addr);
             // Subscribe to robot state topics
             state_socket_->set(zmq::sockopt::subscribe, "rt/lowstate");
             state_socket_->set(zmq::sockopt::subscribe, "rt/secondary_imu");
             state_socket_->set(zmq::sockopt::subscribe, "rt/dex3/left/state");
             state_socket_->set(zmq::sockopt::subscribe, "rt/dex3/right/state");
             state_socket_->set(zmq::sockopt::rcvtimeo, 100);  // 100ms timeout
             // NOTE: Do NOT use conflate=1 here! We subscribe to multiple topics
             // (rt/lowstate, rt/secondary_imu, rt/dex3/*), and conflate is socket-level,
             // not per-topic. It would discard rt/lowstate when rt/secondary_imu arrives!
             // IMPORTANT: Must match sender's SNDHWM to avoid packet loss at 500Hz
             state_socket_->set(zmq::sockopt::rcvhwm, 1000);    // Allow buffering multiple messages
             std::cout << "[ZMQ Bridge] State SUB connected to " << state_addr << std::endl;
 
             // Command publisher (connect to robot's SUB socket)
             cmd_socket_ = std::make_unique<zmq::socket_t>(*context_, zmq::socket_type::pub);
             std::string cmd_addr = "tcp://" + robot_ip + ":" + std::to_string(cmd_port);
             cmd_socket_->connect(cmd_addr);
             cmd_socket_->set(zmq::sockopt::sndhwm, 10);
             std::cout << "[ZMQ Bridge] Command PUB connected to " << cmd_addr << std::endl;
 
             // Wait for ZMQ subscription to propagate (important!)
             std::cout << "[ZMQ Bridge] Waiting for subscription propagation..." << std::endl;
             std::this_thread::sleep_for(std::chrono::milliseconds(2000));
 
             // Start receiver thread (ZMQ for commands, still needed for IMU if not in UDP)
             running_ = true;
             receiver_thread_ = std::thread(&ZmqRobotChannel::ReceiverLoop, this);
 
             // Initialize UDP socket for low-latency state reception
             if (use_udp_) {
                 udp_socket_ = socket(AF_INET, SOCK_DGRAM, 0);
                 if (udp_socket_ < 0) {
                     std::cerr << "[ZMQ Bridge] Failed to create UDP socket" << std::endl;
                     use_udp_ = false;
                 } else {
                     // Set non-blocking
                     int flags = fcntl(udp_socket_, F_GETFL, 0);
                     fcntl(udp_socket_, F_SETFL, flags | O_NONBLOCK);
 
                     // Bind to local port to receive state from robot
                     struct sockaddr_in local_addr;
                     memset(&local_addr, 0, sizeof(local_addr));
                     local_addr.sin_family = AF_INET;
                     local_addr.sin_addr.s_addr = INADDR_ANY;
                     local_addr.sin_port = htons(udp_port_);
 
                     if (bind(udp_socket_, (struct sockaddr*)&local_addr, sizeof(local_addr)) < 0) {
                         std::cerr << "[ZMQ Bridge] Failed to bind UDP socket to port " << udp_port_ << std::endl;
                         close(udp_socket_);
                         udp_socket_ = -1;
                         use_udp_ = false;
                     } else {
                         std::cout << "[ZMQ Bridge] UDP state receiver bound to port " << udp_port_ << std::endl;
                         // Start UDP receiver thread
                         udp_receiver_thread_ = std::thread(&ZmqRobotChannel::UdpReceiverLoop, this);
                     }
                 }
             }
 
             std::cout << "[ZMQ Bridge] Robot channel initialized (compatible with robot/state/bridge.py)" << std::endl;
             if (use_udp_) {
                 std::cout << "[ZMQ Bridge] Using UDP for low-latency state reception (port " << udp_port_ << ")" << std::endl;
             }
             return true;
 
         } catch (const zmq::error_t& e) {
             std::cerr << "[ZMQ Bridge] Failed to initialize: " << e.what() << std::endl;
             return false;
         }
     }
 
     void Stop() {
         running_ = false;
         if (receiver_thread_.joinable()) {
             receiver_thread_.join();
         }
         if (udp_receiver_thread_.joinable()) {
             udp_receiver_thread_.join();
         }
         if (udp_socket_ >= 0) {
             close(udp_socket_);
             udp_socket_ = -1;
         }
         state_socket_.reset();
         cmd_socket_.reset();
         context_.reset();
     }
 
     /**
      * @brief Set callback for LowState messages (same signature as DDS handler).
      */
     void SetLowStateCallback(std::function<void(const void*)> callback) {
         std::lock_guard<std::mutex> lock(callback_mutex_);
         low_state_callback_ = callback;
     }
 
     /**
      * @brief Set callback for secondary IMU messages.
      */
     void SetImuCallback(std::function<void(const void*)> callback) {
         std::lock_guard<std::mutex> lock(callback_mutex_);
         imu_callback_ = callback;
     }
 
     /**
      * @brief Publish LowCmd to robot via ZMQ (same format as robot/state/bridge.py expects).
      */
     bool PublishLowCmd(const LowCmd_& cmd) {
         if (!cmd_socket_) return false;
 
         // ZMQ socket is shared with PublishDex3Cmd / PublishBraincoCmd.
         // Without this, concurrent send() corrupts libzmq's zmq::msg_t
         // → "Assertion failed: check() src/msg.cpp:414" abort. See member doc.
         std::lock_guard<std::mutex> _cmd_lock(cmd_socket_mutex_);
         try {
             // Serialize to msgpack dict (matching Python's low_cmd_to_dict)
             msgpack::sbuffer sbuf;
             msgpack::packer<msgpack::sbuffer> pk(&sbuf);
 
             pk.pack_map(5);
 
             pk.pack("mode_pr");
             pk.pack(static_cast<int>(cmd.mode_pr()));
 
             pk.pack("mode_machine");
             pk.pack(static_cast<int>(cmd.mode_machine()));
 
             pk.pack("motor_cmd");
             pk.pack_array(35);
             for (int i = 0; i < 35; i++) {
                 pk.pack_map(7);
                 pk.pack("mode"); pk.pack(static_cast<int>(cmd.motor_cmd()[i].mode()));
                 pk.pack("q"); pk.pack(static_cast<double>(cmd.motor_cmd()[i].q()));
                 pk.pack("dq"); pk.pack(static_cast<double>(cmd.motor_cmd()[i].dq()));
                 pk.pack("tau"); pk.pack(static_cast<double>(cmd.motor_cmd()[i].tau()));
                 pk.pack("kp"); pk.pack(static_cast<double>(cmd.motor_cmd()[i].kp()));
                 pk.pack("kd"); pk.pack(static_cast<double>(cmd.motor_cmd()[i].kd()));
                 pk.pack("reserve"); pk.pack(static_cast<int>(cmd.motor_cmd()[i].reserve()));
             }
 
             pk.pack("reserve");
             pk.pack_array(4);
             for (int i = 0; i < 4; i++) {
                 pk.pack(static_cast<int>(cmd.reserve()[i]));
             }
 
             pk.pack("crc");
             pk.pack(static_cast<int>(cmd.crc()));
 
             // Send with topic prefix (multipart message) - use DONTWAIT to avoid blocking
             std::string topic = "rt/lowcmd";
             zmq::message_t topic_msg(topic.data(), topic.size());
             zmq::message_t data_msg(sbuf.data(), sbuf.size());
 
             auto rc1 = cmd_socket_->send(topic_msg, zmq::send_flags::sndmore | zmq::send_flags::dontwait);
             auto rc2 = cmd_socket_->send(data_msg, zmq::send_flags::dontwait);
 
             if (!rc1 || !rc2) {
                 // Send would block, skip this message
                 return false;
             }
 
             cmd_count_++;
 
             return true;
 
         } catch (const std::exception& e) {
             std::cerr << "[ZMQ Bridge] Failed to publish LowCmd: " << e.what() << std::endl;
             return false;
         }
     }
 
     /**
      * @brief Publish Dex3 HandCmd to robot via ZMQ (compatible with robot/state/bridge.py).
      *
      * Topic: rt/dex3/left/cmd or rt/dex3/right/cmd
      * Format follows robot/state/wire.py — the robot-side bridge
      * reads {motor_cmd[7], reserve[4]} where each motor_cmd is
      * {mode,q,dq,tau,kp,kd,reserve}.
      */
     bool PublishHandCmd(bool is_left, const HandCmd_& cmd) {
         if (!cmd_socket_) return false;
 
         std::lock_guard<std::mutex> _cmd_lock(cmd_socket_mutex_);
         try {
             msgpack::sbuffer sbuf;
             msgpack::packer<msgpack::sbuffer> pk(&sbuf);
 
             // Top-level map: {motor_cmd, reserve}
             pk.pack_map(2);
 
             pk.pack("motor_cmd");
             pk.pack_array(7);
             for (int i = 0; i < 7; i++) {
                 pk.pack_map(7);
                 pk.pack("mode");    pk.pack(static_cast<int>(cmd.motor_cmd()[i].mode()));
                 pk.pack("q");       pk.pack(static_cast<double>(cmd.motor_cmd()[i].q()));
                 pk.pack("dq");      pk.pack(static_cast<double>(cmd.motor_cmd()[i].dq()));
                 pk.pack("tau");     pk.pack(static_cast<double>(cmd.motor_cmd()[i].tau()));
                 pk.pack("kp");      pk.pack(static_cast<double>(cmd.motor_cmd()[i].kp()));
                 pk.pack("kd");      pk.pack(static_cast<double>(cmd.motor_cmd()[i].kd()));
                 pk.pack("reserve"); pk.pack(static_cast<int>(cmd.motor_cmd()[i].reserve()));
             }
 
             pk.pack("reserve");
             pk.pack_array(4);
             for (int i = 0; i < 4; i++) {
                 pk.pack(static_cast<int>(cmd.reserve()[i]));
             }
 
             std::string topic = is_left ? "rt/dex3/left/cmd" : "rt/dex3/right/cmd";
             zmq::message_t topic_msg(topic.data(), topic.size());
             zmq::message_t data_msg(sbuf.data(), sbuf.size());
 
             auto rc1 = cmd_socket_->send(topic_msg, zmq::send_flags::sndmore | zmq::send_flags::dontwait);
             auto rc2 = cmd_socket_->send(data_msg, zmq::send_flags::dontwait);
             if (!rc1 || !rc2) return false;  // would block; drop
 
             cmd_count_++;
             return true;
 
         } catch (const std::exception& e) {
             std::cerr << "[ZMQ Bridge] Failed to publish HandCmd: " << e.what() << std::endl;
             return false;
         }
     }
 
     /**
      * @brief Publish BrainCo Revo2 6-DOF continuous cmd via ZMQ.
      *
      * Topic: rt/brainco/{left,right}/cmd
      * Format follows robot/state/wire.py:joint_cmd_to_dict.
      *   { "position": [6 floats in 0~1] }
      * Robot side bridge forwards to /joint_commands_{left,right};
      * stark_node drives USB-485.
      */
     bool PublishBraincoCmd(bool is_left, const std::array<double, 6>& cmd) {
         if (!cmd_socket_) return false;
         std::lock_guard<std::mutex> _cmd_lock(cmd_socket_mutex_);
         try {
             msgpack::sbuffer sbuf;
             msgpack::packer<msgpack::sbuffer> pk(&sbuf);
             pk.pack_map(1);
             pk.pack("position");
             pk.pack_array(6);
             for (double v : cmd) pk.pack(v);
 
             std::string topic = is_left ? "rt/brainco/left/cmd" : "rt/brainco/right/cmd";
             zmq::message_t topic_msg(topic.data(), topic.size());
             zmq::message_t data_msg(sbuf.data(), sbuf.size());
             auto rc1 = cmd_socket_->send(topic_msg, zmq::send_flags::sndmore | zmq::send_flags::dontwait);
             auto rc2 = cmd_socket_->send(data_msg, zmq::send_flags::dontwait);
             if (!rc1 || !rc2) return false;
             cmd_count_++;
             return true;
         } catch (const std::exception& e) {
             std::cerr << "[ZMQ Bridge] Failed to publish BraincoCmd: " << e.what() << std::endl;
             return false;
         }
     }
 
     bool HasReceivedState() const { return state_received_; }
     uint64_t GetStateCount() const { return state_count_; }
     uint64_t GetCmdCount() const { return cmd_count_; }
 
 private:
     void ReceiverLoop() {
         std::cout << "[ZMQ Bridge] Receiver thread started" << std::endl;
 
         // Track latest messages for each topic (drain mode)
         LowState_ latest_lowstate;
         IMUState_ latest_imu;
         bool has_lowstate = false;
         bool has_imu = false;
         uint64_t drain_count = 0;
 
         while (running_) {
             try {
                 // Drain all available messages to get the latest state
                 has_lowstate = false;
                 has_imu = false;
 
                 while (true) {
                     zmq::message_t topic_msg, data_msg;
 
                     // Try non-blocking receive
                     auto result = state_socket_->recv(topic_msg, zmq::recv_flags::dontwait);
                     if (!result) break;  // No more messages
 
                     result = state_socket_->recv(data_msg, zmq::recv_flags::dontwait);
                     if (!result) break;
 
                     std::string topic(static_cast<char*>(topic_msg.data()), topic_msg.size());
 
                     if (topic == "rt/lowstate") {
                         // When UDP is enabled, skip ZMQ lowstate - UDP handles it
                         if (use_udp_) {
                             continue;  // Skip, UDP thread handles lowstate
                         }
                         if (DeserializeLowState(data_msg)) {
                             latest_lowstate = current_low_state_;
                             has_lowstate = true;
                             drain_count++;
                         }
                     } else if (topic == "rt/secondary_imu") {
                         // When UDP is enabled, skip ZMQ secondary_imu - UDP handles it
                         if (use_udp_) {
                             continue;
                         }
                         if (DeserializeImu(data_msg)) {
                             latest_imu = current_imu_;
                             has_imu = true;
                         }
                     }
                     // Skip hand states - not needed for SONIC
                 }
 
                 // Process the latest messages
                 if (has_lowstate) {
                     state_received_ = true;
                     state_count_++;
 
                     std::lock_guard<std::mutex> lock(callback_mutex_);
                     if (low_state_callback_) {
                         low_state_callback_(&latest_lowstate);
                     }
                 }
 
                 if (has_imu) {
                     std::lock_guard<std::mutex> lock(callback_mutex_);
                     if (imu_callback_) {
                         imu_callback_(&latest_imu);
                     }
                 }
 
                 // Stats printing disabled (was spammy: every 500 frames at ~500Hz = 1Hz)
                 // Re-enable with ZMQ_BRIDGE_VERBOSE=1 if needed for debugging.
                 if (state_count_.load() > 0 && state_count_.load() % 500 == 0
                     && std::getenv("ZMQ_BRIDGE_VERBOSE")) {
                     std::cout << "[ZMQ Bridge] State rx: " << state_count_.load()
                               << ", drained: " << drain_count << std::endl;
                 }
 
                 // Small sleep to avoid busy loop when no messages
                 if (!has_lowstate && !has_imu) {
                     std::this_thread::sleep_for(std::chrono::microseconds(100));
                 }
 
             } catch (const zmq::error_t& e) {
                 if (running_ && e.num() != EAGAIN) {
                     std::cerr << "[ZMQ Bridge] Receive error: " << e.what() << std::endl;
                 }
             }
         }
 
         std::cout << "[ZMQ Bridge] Receiver thread stopped" << std::endl;
     }
 
     /**
      * @brief UDP receiver loop for low-latency state reception.
      * Receives fixed-size binary packets (368 bytes) with no serialization overhead.
      */
     void UdpReceiverLoop() {
         std::cout << "[ZMQ Bridge] UDP receiver thread started" << std::endl;
 
         UdpStatePacket packet;
         struct sockaddr_in sender_addr;
         socklen_t sender_len = sizeof(sender_addr);
 
         while (running_) {
             ssize_t received = recvfrom(udp_socket_, &packet, sizeof(packet), 0,
                                         (struct sockaddr*)&sender_addr, &sender_len);
 
             if (received == sizeof(UdpStatePacket)) {
                 // Verify magic
                 if (memcmp(packet.magic, UDP_STATE_MAGIC, 4) != 0) {
                     continue;  // Invalid packet
                 }
 
                 // Unpack into LowState_
                 {
                     std::lock_guard<std::mutex> lock(udp_state_mutex_);
 
                     udp_low_state_.tick() = packet.tick;
 
                     // Motor states (q, dq)
                     for (int i = 0; i < 35; i++) {
                         udp_low_state_.motor_state()[i].q() = packet.q[i];
                         udp_low_state_.motor_state()[i].dq() = packet.dq[i];
                     }
 
                     // Primary IMU
                     for (int i = 0; i < 4; i++) {
                         udp_low_state_.imu_state().quaternion()[i] = packet.imu_quat[i];
                     }
                     for (int i = 0; i < 3; i++) {
                         udp_low_state_.imu_state().gyroscope()[i] = packet.imu_gyro[i];
                         udp_low_state_.imu_state().accelerometer()[i] = packet.imu_accel[i];
                     }
 
                     // Secondary IMU
                     for (int i = 0; i < 4; i++) {
                         udp_sec_imu_.quaternion()[i] = packet.sec_imu_quat[i];
                     }
                     for (int i = 0; i < 3; i++) {
                         udp_sec_imu_.gyroscope()[i] = packet.sec_imu_gyro[i];
                         udp_sec_imu_.accelerometer()[i] = packet.sec_imu_accel[i];
                     }
                 }
 
                 state_received_ = true;
                 udp_state_count_++;
 
                 // Note: Observation logging is now done in LowStateHandler (shared by DDS and UDP modes)
 
                 // Call the callback with UDP state
                 {
                     std::lock_guard<std::mutex> lock(callback_mutex_);
                     if (low_state_callback_) {
                         std::lock_guard<std::mutex> state_lock(udp_state_mutex_);
                         low_state_callback_(&udp_low_state_);
                     }
                     if (imu_callback_) {
                         std::lock_guard<std::mutex> state_lock(udp_state_mutex_);
                         imu_callback_(&udp_sec_imu_);
                     }
                 }
 
             } else if (received < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                 // No data available, sleep a bit
                 std::this_thread::sleep_for(std::chrono::microseconds(100));
             } else if (received > 0) {
                 // Wrong size packet
                 static int bad_packet_count = 0;
                 if (++bad_packet_count <= 5) {
                     std::cerr << "[ZMQ Bridge] UDP bad packet size: " << received
                               << " (expected " << sizeof(UdpStatePacket) << ")" << std::endl;
                 }
             }
         }
 
         std::cout << "[ZMQ Bridge] UDP receiver thread stopped" << std::endl;
     }
 
     bool DeserializeLowState(const zmq::message_t& msg) {
         try {
             msgpack::object_handle oh = msgpack::unpack(
                 static_cast<const char*>(msg.data()), msg.size());
             msgpack::object obj = oh.get();
 
             if (obj.type != msgpack::type::MAP) return false;
 
             std::map<std::string, msgpack::object> map;
             obj.convert(map);
 
             // Parse basic fields
             if (map.count("mode_pr")) current_low_state_.mode_pr() = map["mode_pr"].as<uint8_t>();
             if (map.count("mode_machine")) current_low_state_.mode_machine() = map["mode_machine"].as<uint8_t>();
             if (map.count("tick")) current_low_state_.tick() = map["tick"].as<uint32_t>();
             if (map.count("crc")) current_low_state_.crc() = map["crc"].as<uint32_t>();
 
             // Parse IMU state
             if (map.count("imu_state")) {
                 std::map<std::string, msgpack::object> imu_map;
                 map["imu_state"].convert(imu_map);
 
                 if (imu_map.count("quaternion")) {
                     std::vector<double> q;
                     imu_map["quaternion"].convert(q);
                     for (size_t i = 0; i < std::min(q.size(), (size_t)4); i++) {
                         current_low_state_.imu_state().quaternion()[i] = static_cast<float>(q[i]);
                     }
                 }
                 if (imu_map.count("gyroscope")) {
                     std::vector<double> g;
                     imu_map["gyroscope"].convert(g);
                     for (size_t i = 0; i < std::min(g.size(), (size_t)3); i++) {
                         current_low_state_.imu_state().gyroscope()[i] = static_cast<float>(g[i]);
                     }
                 }
                 if (imu_map.count("accelerometer")) {
                     std::vector<double> a;
                     imu_map["accelerometer"].convert(a);
                     for (size_t i = 0; i < std::min(a.size(), (size_t)3); i++) {
                         current_low_state_.imu_state().accelerometer()[i] = static_cast<float>(a[i]);
                     }
                 }
                 if (imu_map.count("rpy")) {
                     std::vector<double> r;
                     imu_map["rpy"].convert(r);
                     for (size_t i = 0; i < std::min(r.size(), (size_t)3); i++) {
                         current_low_state_.imu_state().rpy()[i] = static_cast<float>(r[i]);
                     }
                 }
             }
 
             // Parse motor states
             if (map.count("motor_state")) {
                 std::vector<msgpack::object> motors;
                 map["motor_state"].convert(motors);
 
                 for (size_t i = 0; i < std::min(motors.size(), (size_t)35); i++) {
                     std::map<std::string, msgpack::object> m;
                     motors[i].convert(m);
 
                     if (m.count("mode")) current_low_state_.motor_state()[i].mode() = m["mode"].as<uint8_t>();
                     if (m.count("q")) current_low_state_.motor_state()[i].q() = m["q"].as<float>();
                     if (m.count("dq")) current_low_state_.motor_state()[i].dq() = m["dq"].as<float>();
                     if (m.count("ddq")) current_low_state_.motor_state()[i].ddq() = m["ddq"].as<float>();
                     if (m.count("tau_est")) current_low_state_.motor_state()[i].tau_est() = m["tau_est"].as<float>();
                 }
             }
 
             return true;
 
         } catch (const std::exception& e) {
             std::cerr << "[ZMQ Bridge] Failed to deserialize LowState: " << e.what() << std::endl;
             return false;
         }
     }
 
     bool DeserializeImu(const zmq::message_t& msg) {
         try {
             msgpack::object_handle oh = msgpack::unpack(
                 static_cast<const char*>(msg.data()), msg.size());
             msgpack::object obj = oh.get();
 
             if (obj.type != msgpack::type::MAP) return false;
 
             std::map<std::string, msgpack::object> map;
             obj.convert(map);
 
             if (map.count("quaternion")) {
                 std::vector<double> q;
                 map["quaternion"].convert(q);
                 for (size_t i = 0; i < std::min(q.size(), (size_t)4); i++) {
                     current_imu_.quaternion()[i] = static_cast<float>(q[i]);
                 }
             }
             if (map.count("gyroscope")) {
                 std::vector<double> g;
                 map["gyroscope"].convert(g);
                 for (size_t i = 0; i < std::min(g.size(), (size_t)3); i++) {
                     current_imu_.gyroscope()[i] = static_cast<float>(g[i]);
                 }
             }
             if (map.count("accelerometer")) {
                 std::vector<double> a;
                 map["accelerometer"].convert(a);
                 for (size_t i = 0; i < std::min(a.size(), (size_t)3); i++) {
                     current_imu_.accelerometer()[i] = static_cast<float>(a[i]);
                 }
             }
             if (map.count("rpy")) {
                 std::vector<double> r;
                 map["rpy"].convert(r);
                 for (size_t i = 0; i < std::min(r.size(), (size_t)3); i++) {
                     current_imu_.rpy()[i] = static_cast<float>(r[i]);
                 }
             }
 
             return true;
 
         } catch (const std::exception& e) {
             std::cerr << "[ZMQ Bridge] Failed to deserialize IMU: " << e.what() << std::endl;
             return false;
         }
     }
 
 private:
     std::string robot_ip_;
     int state_port_;
     int cmd_port_;
 
     std::unique_ptr<zmq::context_t> context_;
     std::unique_ptr<zmq::socket_t> state_socket_;
     std::unique_ptr<zmq::socket_t> cmd_socket_;
     // ZMQ sockets are NOT thread-safe. PublishLowCmd (500Hz command_writer) and
     // PublishDex3Cmd / PublishBraincoCmd (50Hz hand control) all share cmd_socket_.
     // Concurrent send() corrupts libzmq's zmq::msg_t internal state → "Assertion
     // failed: check() src/msg.cpp:414". Serialize all three with this mutex.
     std::mutex cmd_socket_mutex_;
 
     std::thread receiver_thread_;
     std::thread udp_receiver_thread_;
     std::atomic<bool> running_;
     std::atomic<bool> state_received_;
     std::atomic<uint64_t> state_count_{0};
     std::atomic<uint64_t> cmd_count_{0};
     std::atomic<uint64_t> udp_state_count_{0};
 
     // UDP state reception
     int udp_socket_;
     int udp_port_;
     bool use_udp_;
     LowState_ udp_low_state_;
     IMUState_ udp_sec_imu_;
     std::mutex udp_state_mutex_;
 
     // Current state buffers
     LowState_ current_low_state_;
     IMUState_ current_imu_;
 
     std::mutex callback_mutex_;
     std::function<void(const void*)> low_state_callback_;
     std::function<void(const void*)> imu_callback_;
 };
 