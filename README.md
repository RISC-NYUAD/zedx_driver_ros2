# zedx_driver_ros2

ROS 2 body tracking, AprilTag fusion, and human-to-G1 retargeting for ZED X (multi-camera via ZED Box) and USB ZED cameras (ZED / ZED 2 / ZED 2i / ZED Mini).

## Hardware Setup

<p align="center">
  <img src="docs/hardware_setup.png" alt="setup" />
</p>

## Installation

1. Clone:
   ```bash
   git clone --recursive https://github.com/Abanesjo/zedx_driver_ros2
   ```

2. Configure Zenoh in `src/RMW_ZENOH_ROUTER_CONFIG.json5`:
   - **ZED Box / single machine:** leave as is.
   - **Workstation:** add the ZED Box IP to `connect.endpoints` (e.g. `["tcp/192.168.0.133:7447"]`).

3. Set `FROM` and `ROS_DISTRO` in `docker/Dockerfile` (all ROS peers must match distro):

   | Machine | `FROM` | `ROS_DISTRO` |
   | --- | --- | --- |
   | Workstation (RTX GPU) | `stereolabs/zed:5.3-gl-devel-cuda12.8-ubuntu24.04` | `jazzy` |
   | JetPack 6 Jetson / ZED Box | `stereolabs/zed:5.3.0-py-devel-l4t-r36.4` | `humble` |

4. Start container:
   ```bash
   cd docker && docker compose up
   ```

## Command Guide

Run inside the container (`docker exec -it zedx_driver_ros2 bash`).

### 0. Zenoh Router (required once per machine)
```bash
ros2 run rmw_zenoh_cpp rmw_zenohd
```

### 1. ZED X (multi-camera via ZED Box)
```bash
# On ZED Box: stream cameras
ros2 launch zed_launcher server.launch.xml

# On Workstation: fused body tracking + AprilTag
ros2 launch zed_launcher body_tracking.launch.xml debug:=true rviz:=true

# On Workstation: G1 retargeting + collision capsules
ros2 launch human_mapping human_mapping.launch.xml
```

### 2. ZED (single USB camera: ZED / ZED 2 / ZED 2i / ZED Mini)
```bash
# Pane 1: direct USB body tracking (no stream server or calibration file)
ros2 launch zed_launcher zed.launch.xml debug:=true rviz:=true

# Pane 2: G1 retargeting + collision capsules
ros2 launch human_mapping human_mapping.launch.xml
```

### 3. Simulated Skeletons (from `g1_upperbody_ros2`)
```bash
ros2 launch human_mapping human_mapping.launch.xml publish_colliders:=false
```

![rviz](docs/rviz.png)

## Configuration

| File | Purpose |
| --- | --- |
| `src/zed_launcher/config/body_tracking.yaml` | ZED X body tracking, fusion, and AprilTag parameters |
| `src/zed_launcher/config/zed.yaml` | Single USB ZED overrides (`camera_resolution`, `camera_fps`, `body_format`, `camera_serials`, etc.) |
| `src/zed_launcher/config/server.yaml` | ZED Box stream server settings and ports |
| `src/human_mapping/config/human_mapping.yaml` | G1 retargeting IK/FK, filtering, and collider parameters |
| `src/zed_launcher/calibration/zedx/calibration.json` | ZED360 multi-camera calibration for ZED X |
| `src/zed_launcher/calibration/zed/calibration.json` | ZED360 multi-camera calibration for USB ZEDs |

## Outputs

| Topic | Type | Description |
| --- | --- | --- |
| `/human/upper_body_targets` | `sensor_msgs/JointState` | 11 G1 upper-body targets (waist, shoulders, elbows) |
| `/human/pose` | `geometry_msgs/PoseStamped` | Filtered pelvis position and yaw heading |
| `/human/colliders` | `g1_cbf_msg/CapsuleArray` | Collision capsules for all tracked humans |
