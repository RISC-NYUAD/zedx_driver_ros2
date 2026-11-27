# zedx_driver_ros2

ROS 2 bringup and fused body tracking for ZED X cameras. The cameras connect to a ZED Box while primary compute runs on a networked workstation with an RTX GPU.

## Hardware Setup

The system is setup and connected as shown below.

<p align="center">
  <img src="docs/hardware_setup.png" alt="setup" />
</p>

## Installation

Run the following steps on both the ZED Box and the networked workstation:

1. Clone the repository:
   ```bash
   git clone --recursive https://github.com/Abanesjo/zedx_driver_ros2
   ```

2. Configure Zenoh (`src/RMW_ZENOH_ROUTER_CONFIG.json5`):
   - **ZED Box:** leave as is.
   - **Workstation:** add the ZED Box router IP to `connect.endpoints`, e.g. `endpoints: ["tcp/192.168.0.133:7447"]`.

3. In `docker/Dockerfile`, set `FROM` and `ROS_DISTRO` to match the machine:

   | Machine | `FROM` | `ROS_DISTRO` |
   |---|---|---|
   | Workstation with RTX GPU | `stereolabs/zed:5.3-gl-devel-cuda12.8-ubuntu24.04` | `jazzy` |
   | JetPack 6 Jetson / ZED Box | `stereolabs/zed:5.3.0-py-devel-l4t-r36.4` | `humble` |

   All machines exchanging ROS topics must use the same ROS distro (`rmw_zenoh` does not bridge Humble and Jazzy). The camera stream between `server.launch.xml` and `body_tracking.launch.xml` is not a ROS topic and is unaffected.

4. Build and start the container:
   ```bash
   cd docker
   docker compose up
   ```

## Usage

All commands below are run inside the container (`docker exec -it zedx_driver_ros2 bash`).

**On the ZED Box:**

1. Start the Zenoh router and leave it running:
   ```bash
   ros2 run rmw_zenoh_cpp rmw_zenohd
   ```

2. Start the ZED stream server:
   ```bash
   ros2 launch zed_launcher server.launch.xml
   ```

**On the Workstation:**

1. Start the Zenoh router and leave it running:
   ```bash
   ros2 run rmw_zenoh_cpp rmw_zenohd
   ```

2. Start body tracking (set `debug:=false` to improve performance):
   ```bash
   ros2 launch zed_launcher body_tracking.launch.xml debug:=true rviz:=true
   ```
   *(Optional: this can also be run directly on the ZED Box.)*

3. Start human angle calculation and collision capsules:
   ```bash
   ros2 launch human_mapping human_mapping.launch.xml
   ```

![rviz](docs/rviz.png)

## Mimic output

`human_mapping_node` follows one tracked person and publishes what a robot needs to copy them. Both topics are BEST_EFFORT, VOLATILE, depth 1, and carry the skeleton's stamp. The colliders are not limited to that person; see the last point below.

| Topic | Type | Content |
|---|---|---|
| `/human/upper_body_targets` | `sensor_msgs/JointState` | 11 G1 joint targets (waist, shoulders, elbows). Falls back to the home pose when no skeleton has arrived for `stale_timeout_sec`. |
| `/human/pose` | `geometry_msgs/PoseStamped` | Filtered pelvis position and the heading as a yaw-only orientation, in the skeleton's frame. Not published while the skeleton is stale or the heading cannot be measured. |

- **Body format:** `BODY_18`, `BODY_34` and `BODY_38` all give joint angles. `BODY_18` has no pelvis keypoint, so the pelvis is the midpoint of the hips. While one hip is hidden, the neck carries the body instead: the arms keep following, the waist targets hold, and the pose continues from the shoulder line. A person whose hips have not both been seen yet gives nothing.
- **Heading:** the horizontal direction at right angles to the hip line, smoothed by `heading_ema_alpha`. When a hip is missing, the shoulder line is used with the last measured waist twist taken off. No pose is published while the line is shorter than 8 cm in the horizontal plane, as for a person seen side-on by one camera.
- **Who is followed:** the most confident person at first. The node then stays with that person until they leave the skeleton message or stop giving a usable skeleton, or until another person has had `selection_switch_margin` (10) more confidence for `selection_switch_frames` (30) messages in a row.
- **Jumps:** a pelvis more than `root_jump_distance_m` (0.5 m) or a heading more than `heading_jump_deg` (60°) from the filtered value is not a movement but another person or a new track. A single such message is ignored. After `jump_confirm_frames` (5) in a row, `/human/pose` steps there in one message, so a consumer that compares consecutive poses can re-anchor; until then the pose holds its position, or is not published while it is the heading that jumped. The pose also restarts at the measured pose, unsmoothed, after the person has given nothing usable for `point_filter_reset_gap_sec` (0.5 s). The joint targets do not step: they move to the new pose at `angle_max_rate_deg`, and after a fallback to the home pose they start from the home pose.
- **Arms raised sideways:** within 20° of the shoulder line the shoulder pitch cannot be measured and its target holds; the roll target carries the raise. Above that, the arm is followed with the pitch turned over the top.
- **No calibration pose:** the robot copies your angles as they are measured (`signs` × angle + `bias` in `human_mapping.yaml`), whatever you were doing when the node started. `bias` is the G1's angle where the measured one is zero: 1.385 rad at the elbows, a few hundredths at the shoulders. `q_home` is only what is published while nobody is tracked. With straight elbows the shoulder yaw cannot be measured and holds its last target.
- **Colliders:** `/human/body_colliders` carries the capsules of every person in the skeleton message, not only of the one who is followed. The followed person's capsules keep their plain names (`torso`, ...); the others are prefixed with `body<label_id>/`, or `untracked<n>/` without a tracking id. A person who drops out of the messages keeps their last capsules for `capsule_missing_hold_sec` (0.25 s); when a message has nobody in it, the last colliders stay until `stale_timeout_sec`. The fusion node publishes a single person unless `body_tracking.launch.xml` is started with `single_body_enabled:=false`, so more than one person needs that argument.

To feed it simulated skeletons from another container on the same Zenoh router, where the simulation already publishes `/human/colliders`, leave the collider merge and marker nodes out:

```bash
ros2 launch human_mapping human_mapping.launch.xml publish_colliders:=false
```

## Calibration

To calibrate the ZED X cameras, update `src/zed_launcher/calibration/zedx/calibration.json` with the output from [ZED360](https://www.stereolabs.com/docs/fusion/zed360) and rebuild `zed_launcher`.

## ZED Mini

One USB ZED Mini plugged directly into a computer is also supported, without a stream server and without a calibration file. Start the Zenoh router as above, then run:

```bash
ros2 launch zed_launcher zed_mini.launch.xml debug:=true rviz:=true
```

- It uses `BODY_38`. With `BODY_18` the joint angles from `human_mapping` were far off, probably because Fusion passes a `BODY_18` skeleton on as `BODY_34`, whose spine and clavicle keypoints are not detected.
- Override resolution and frame rate with `camera_resolution:=` and `camera_fps:=` (valid combinations are listed in `src/zed_launcher/launch/zed_mini.launch.xml`).
- The launch opens whichever ZED is plugged in. With several connected, pass `camera_serials:="[<serial>]"` (shown by `ZED_Explorer -a`).
- `fusion_world` is at the camera's left lens, levelled by the camera's IMU, with x along the camera's heading, so skeletons are relative to the camera. g1_upperbody_ros2's `vicon.launch.xml` places it in the room from the Vicon subject `zed_mini`.
- Two ZED Minis still need a ZED360 calibration such as `src/zed_launcher/calibration/zedm/calibration.json`; the arguments are listed at the top of the launch file.
