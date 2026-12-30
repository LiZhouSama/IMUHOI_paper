# IMUHOI Capture Studio (`demo/`)

面向 **IMUHOI++（6 人体 IMU + 1 物体 IMU + `t=0` 初始状态）** 的高精度实时采集、标定对齐、裁剪导出与离线 AI 推理预览工作站。完全基于 **WSL Conda `SAGE` 后端 + 浏览器 3D Web Studio**，无需 Windows Python，0 传感器连接也可直接启动并内置物理仿真模拟器。

---

## 1. 快速启动 / Quick Start

### 方式一：Windows 一键双击启动（最推荐 / One-Click Launcher）

直接在 Windows 资源管理器双击：

- **`demo\启动IMUHOI采集台.bat`**

启动器会自动完成全部流程：
1. 在 WSL 中后台启动 SAGE 后端服务（日志保存于 `demo/logs/backend.log`）；
2. 等待 HTTP `8765` / WebSocket `8766` 就绪后自动在浏览器打开 `http://127.0.0.1:8765`；
3. 在当前终端运行 Windows `.NET` 硬件中继（自动探测 TB100 串口 + 转发 Xsens UDP `9763`）；
4. **一键安全关闭**：在网页右上角点击 **`停止后端`**（或在中继窗口按 `Ctrl+C`），即可自动释放 TB100 串口并同时退出中继与 WSL 后端，不留僵尸进程。

### 方式二：WSL 命令行启动 / CLI Mode

在 **WSL** 中运行启动脚本（自动检查前端构建产物并启动 HTTP `8765` + WebSocket `8766` + Xsens UDP `9763` + Relay TCP `17900`）：

```bash
cd /mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI
bash demo/launch.sh
```

如需无硬件直接体验完整标定、验证、录制、裁剪和 IMUHOI++ 推理流程，追加 `--mock` 启动内置仿真器：

```bash
bash demo/launch.sh --mock
```

在 Windows **Chrome / Edge** 打开：

- Studio Web UI: `http://127.0.0.1:8765`
- 自定义端口参数：`--http-port 8765 --ws-port 8766 --udp-port 9763 --relay-port 17900 --mock`

---

## 2. 传感器接入方式 / Sensor Connection

### 2.1 Xsens MVN Network Streamer（必填勾选！）

在 Windows 的 **Xsens MVN Analyze / Animate → Options → Network Streamer** 中：

- **Protocol**: `UDP`, **Port**: `9763`
- **Target IP**:
  - **推荐（使用 Windows Relay）**：填 `127.0.0.1`（WSL 重启无需改 IP）
  - **直连 WSL**：填启动横幅或网页顶部显示的当前 WSL `eth0` IP（如 `172.22.x.x`）
- **必须勾选的 Stream Data 选项**：
  - ✅ **`Quaternion`** (`MXTP02` — 60 Hz 全身骨骼 + 手指姿态，驱动 3D SMPL-H 与手掌锚点)
  - ✅ **`Motion Tracker Kinematics`** (`MXTP23` — 60 Hz 物理 MTw 原始 `free_acc` + 传感器局部 `ang_vel`，驱动真实 6-IMU 与动态陀螺偏航标定；若未勾选，界面会弹出红色告警)

### 2.2 TB100 物体 IMU（两种免 Windows Python 接入方式）

1. **推荐：Windows `.NET` Hardware Relay（同时转发 COM 串口 + Localhost Xsens UDP）**
   在 Windows PowerShell 中复制运行启动横幅给出的命令（零依赖内置 .NET，使用 Windows `Stopwatch` QPC 统一打时标）：

   ```powershell
   powershell -ExecutionPolicy Bypass -File "D:\a_WORK\Projects\PhD\tasks\IMUHOI\demo\scripts\win_sensor_relay.ps1" -ComPort AUTO -Baud 115200 -UdpPort 9763 -WslPort 17900
   ```

   可指定具体串口如 `-ComPort COM4`，或使用 `-DisableUdp` / `-DisableSerial` 单独启用某一链路。

2. **免脚本备选：浏览器 Web Serial API**
   在 Chrome/Edge 打开 `http://127.0.0.1:8765` → **Stage 1 Connect** → 点击 **Connect via Browser Web Serial**，选择 TB100 对应的 COM 口即可直接通过 `/ws/ingest/tb100`（带 4-timestamp RTT 时钟同步）推流至 WSL 后端。

---

## 3. 四阶段标准采集流程 / 4-Stage Capture Workflow

| 阶段 | 名称 | 核心操作与物理含义 |
|---|---|---|
| **Stage 1** | **Connect** | 确认 `MXTP02`、`MXTP23` 6-IMU（Pelvis, L/R LowerLeg, Head, L/R Forearm）及 TB100 全部在线；选择或上传物体 `.obj/.glb/.stl` 网格（或使用 `No Mesh: Point + RGB Triad` 纯坐标系模式），加载/保存安装配置（Mounting Profile）。 |
| **Stage 2** | **Calibrate** | ① **人体 6-IMU 标定**：保持平稳 N/T-Pose 2 秒，标定 `R_S_from_B[6]` 与地面偏移 `floor_shift_y`；<br>② **物体安装外参 (`R_sensor_from_obj`)**：使用 `Level on Table` 一键水平对齐或 `2-Pose Gravity Jig` 两姿态重力标定（可选填杠杆臂 `lever_arm_sensor_m`）；<br>③ **世界偏航角 + 延迟同步 (`psi`, `dt`)**：单手紧握物体做 3–5 秒 **3D 八字多轴旋转 + 短停顿**，通过角速度自由矢量精确求解纯 `SO(2)` Y 轴偏航与系统延迟 `dt`（亦提供静态朝向一键回退）；<br>④ **物体 `t=0` 初始位置 (`obj_trans_init`)**：支持 **Dock 探针 / 单掌轻触 / 双掌对称夹持 (Bimanual Clamp) / 手动输入** + 桌面/地面贴合，并确认 `contact_init`。 |
| **Stage 3** | **Verify** | 握住物体点击 **Lock Rigid Grasp (`G0`)**，3D 视口在手掌处叠加**实测物体坐标系**与**预测刚性握持坐标系 (`R_WH @ G0`)**，实时监控测地旋转误差（°）、静态重力残差（`m/s²`，立刻暴露加速度符号错误）及 6-IMU 静止 RMS。绿灯通过后点击 **Approve & Enter Record**。 |
| **Stage 4** | **Record & Playback** | 确认本条物体 `t=0` 初始位置后，可勾选 **录制时叠加实时 AI 推理（10 帧 = 0.33 s 前瞻，预加载至 GPU 待命，O(W) 滑窗 + CUDA Graph）**；输入序列名并点击 **REC** 即以录制首帧 `t=0` 初始化并在录制期间实时叠加预测人体、预测物体轨迹与接触状态（支持 `-10 帧真值对齐` 与录制中重置初值），点击 **STOP** 立即停止实时推理、保存无损 `.npz` 并**自动导出双兼容 `.pt`**。采集库支持回放裁剪 `[In / Out]`、离线全序列 IMU-HOI++ 推理以及单条采集/裁剪 `.pt` 安全删除（自动清理关联 `_infer.pt`）。 |

---

## 4. 导出目录与 `.pt` 字段说明 / Export Layout & `.pt` Schema

每次录制保存在 `demo/captures/<take_id>/`（原始数据永不覆写）：

```text
demo/captures/<take_id>/
├── session_meta.json
├── calibration.json
├── raw/
│   ├── mxtp02_pose.npz          # 无损 60 Hz Xsens 全身 + 手指姿态
│   ├── mxtp23_trackers.npz      # 无损 60 Hz 全量物理 MTw 原始通道
│   └── tb100_imu.npz            # 无损 ~133 Hz TB100 四元数/加速度/陀螺/解回绕时间戳
└── exports/
    ├── <seq_name>.pt            # 30 Hz 双兼容 IMUHOI++ 标准序列
    ├── <seq_name>_crop_<a>_<b>.pt
    └── <seq_name>_infer.pt      # IMU-HOI++ B2-Gate 推理叠加包
```

### 导出 `.pt` 核心键（兼容 `IMUDataset` / `vis_IMUHOI.py` / `eval_IMUHOI.py` 与 `IMUHOIModel.inference`）

- **规范头信息**：`seq_name`, `dataset="imuhoi_demo_capture"`, `body_model_type="smplh"`, `gender="neutral"`, `canonical_body_model_gender="neutral"`, `canonical_betas="zero"`, `canonical_skeleton_version=1`, `frame_rate=30.0`, `has_object`, `obj_name`, `obj_mesh_path`
- **30 Hz 地面贴合 SMPL-24 人体**（Y-up，+Z 朝前，脚部 `[7,8,10,11]` `min_y == 0`）：`pose [T, 72]`, `pose_hand [T, 90]`, `betas [16]`, `trans [T, 3]`, `position_global_full_gt_world [T, 24, 3]`（`22,23` 为 SMPL-H `25,40` 左右手掌 MCP）, `rotation_global [T, 24, 3, 3]`, `rotation_local_full_gt_list [T, 144]`（PyTorch3D 前两行 6D）
- **6+1 IMU 张量**：
  - `human_imu [T, 6, 9]`（同时完整保存 `human_imu_real [T, 6, 9]`, `human_imu_synth [T, 6, 9]`, `xsens_6imu_acc_smpl [T, 6, 3]`, `xsens_6imu_ori_smpl [T, 6, 3, 3]`）
  - `human_imu` 与 `human_imu_real` 的加速度已从绑带位置换算到训练用的取点（骨盆、左右脚踝、头、左右手腕）。真实的小腿传感器绑在膝盖下方，走路时的加速度只有脚踝处的一半左右，不换算会让模型低估行走速度。偏移在 `demo/backend/config.py` 的 `HUMAN_LEVER_ARMS_M` ，由 33 条采集拟合；录制中的实时推理使用同一组偏移。`export_take_to_imuhoi(..., human_lever_arm=False)` 可以关闭，字段 `human_lever_arm` 记录是否换算；没有这个字段的旧文件都没有换算。`xsens_6imu_acc_smpl` 始终是传感器原位的加速度
  - `obj_imu [T, 9]` & `obj_imu_real [T, 9]`（世界系线性加速度 `[+a_linear_smpl]` + 世界系 `rot6d(R_smpl_from_obj)`）
  - `obj_rot [T, 3, 3]`, `obj_rot_6d [T, 6]`, `obj_scale [T]`, `obj_trans_init [3]`, `obj_trans [T, 3]`, `obj_trans_source`, `contact_init [3]`, `lhand_contact`, `rhand_contact`, `obj_contact`, `lfoot_contact`, `rfoot_contact`
