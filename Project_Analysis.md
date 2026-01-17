# NavRL_ROS1_ws 项目详细分析文档

## 1. 项目概述
`NavRL_ROS1_ws` 是一个基于 **强化学习 (Reinforcement Learning, RL)** 的无人机 (UAV) 避障导航系统。该项目旨在实现在包含复杂静态障碍物和动态障碍物的环境中，通过深度强化学习生成的策略进行实时、自主的路径规划与导航。

项目结合了最先进的 RL 算法 (PPO) 和传统的几何安全约束 (ORCA)，在保证导航效率的同时，极大提升了飞行安全性。

---

## 2. 核心包功能说明

项目位于 `src/ros1` 目录下，由以下四个核心 ROS 功能包组成：

### 2.1 navigation_runner
**功能：** 导航核心逻辑与决策中心。
- **PPO 策略推理**：通过 `ppo.py` 加载预训练好的 PyTorch 模型，根据当前观测（LiDAR、状态、动态障碍物）输出速度动作。
- **导航控制**：`navigation_node.py` 负责维护状态机（起飞、目标旋转、导航循环），并将 RL 动作转换为具体的 ROS 指令。
- **安全屏蔽 (Safety Shielding)**：`safe_action_node` 使用 C++ 实现，集成 ORCA 算法。它作为最后一道防线，对 RL 生成的可能存在风险的速度指令进行在线修正。

### 2.2 map_manager
**功能：** 静态环境的感知与地图维护。
- **体素地图 (Occupancy Map)**：基于传感器数据构建三维体素地图，用于识别静态障碍物。
- **射线投射 (Raycast)**：提供 `RayCast.srv` 服务，允许导航节点模拟 LiDAR 观测，从而在不需要真实物理激光雷达的情况下获取环境特征。
- **ESDF 地图**：支持生成欧式带符号距离场 (ESDF)，为路径优化提供距离信息。

### 2.3 onboard_detector
**功能：** 动态障碍物的实时检测与追踪。
- **目标检测**：利用 YOLO (ShuffleNetV2 骨干网络) 在图像中识别动态物体。
- **状态追踪**：结合卡尔曼滤波 (Kalman Filter) 预测动态障碍物的位置、速度和大小。
- **信息共享**：通过 `GetDynamicObstacles.srv` 向导航系统提供周围动态障碍物的结构化数据。

### 2.4 uav_simulator
**功能：** 物理仿真环境与无人机模型。
- **Gazebo 场景**：内置多种实验环境（走廊、隧道、房间等），支持动态障碍物的随机生成。
- **插件支持**：包含无人机动力学插件和障碍物运动控制插件。
- **多平台支持**：支持原生简单无人机模型控制，也兼容 PX4/MAVROS 飞控架构。

---

## 3. 核心技术点

### 3.1 深度强化学习 (PPO)
系统采用 **Proximal Policy Optimization (PPO)** 算法进行端到端学习。
- **观测空间 (Observation Space)**：
  - 模拟 LiDAR 扫描数据（360度多线激光）。
  - 无人机自身状态（相对目标的位置、速度、偏航角）。
  - 周围动态障碍物的预测状态（位置、速度矢量）。
- **动作空间 (Action Space)**：三维速度矢量 $(v_x, v_y, v_z)$。

### 3.2 安全屏蔽机制 (Safety Shielding)
项目采用了一种 **学习+规则** 的混合架构。
- 当 RL 策略给出速度指令后，系统会调用安全屏蔽服务。
- 安全屏蔽节点利用 **ORCA (Optimal Reciprocal Collision Avoidance)** 算法，在速度空间内寻找一个最接近 RL 原始意图且绝对不碰撞的合法速度。
- 这种机制解决了 RL 策略在未见场景下可能出现的鲁棒性问题。

### 3.3 动静分离感知架构
项目将环境感知解耦为两个独立流：
1. **静态流**：通过地图管理系统处理不可移动的墙壁、家具等。
2. **动态流**：通过视觉检测和追踪系统处理移动的人、车或其他无人机。
这种设计使得导航系统能够针对不同特性的障碍物采取最优的规避策略。

---

## 4. 关键文件索引

- **[ppo.py](file:///home/asshone/NavRL_ROS1_ws/src/ros1/navigation_runner/scripts/ppo.py)**: 定义 PPO 网络结构与推理逻辑。
- **[navigation.py](file:///home/asshone/NavRL_ROS1_ws/src/ros1/navigation_runner/scripts/navigation.py)**: 实现具体的导航控制循环与服务调用。
- **[safeAction.cpp](file:///home/asshone/NavRL_ROS1_ws/src/ros1/navigation_runner/include/navigation_runner/safeAction.cpp)**: 安全屏蔽算法的核心 C++ 实现。
- **[occupancyMap.cpp](file:///home/asshone/NavRL_ROS1_ws/src/ros1/map_manager/include/map_manager/occupancyMap.cpp)**: 地图构建与管理逻辑。
- **[yolo_detector.py](file:///home/asshone/NavRL_ROS1_ws/src/ros1/onboard_detector/scripts/yolo_detector/yolo_detector.py)**: 动态障碍物检测代码。

---

## 5. 项目运行流程简述
1. **环境启动**：启动 `uav_simulator` 中的 Gazebo 场景。
2. **感知启动**：运行 `map_manager` 和 `onboard_detector` 节点开始构建地图和追踪动态物体。
3. **安全启动**：运行 `safe_action_node` 准备进行速度指令修正。
4. **导航启动**：运行 `navigation_node.py` 加载模型，无人机自动起飞并等待目标指令。
5. **任务执行**：用户在 Rviz 中给定目标点，无人机通过 PPO 策略实时避障并飞往目标。
