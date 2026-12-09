LAUNCH INSTRUCTIONS:

Enable Comms:
ros2 run ur7e_utils enable_comms

Turn on Camera:
ros2 launch realsense2_camera rs_launch.py pointcloud.enable:=true rgb_camera.color_profile:=640x480x30 align_depth.enable:=true

Set speed high enough to not jitter (set to 0.3 when done):
ros2 service call /io_and_status_controller/set_speed_slider   ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.8}"

Launch:
ros2 launch sat_tracker demo.launch.py



I am building a ROS 2 Python (`rclpy`) project for an indoor, fixed Universal Robots **UR7e** arm with a flange-mounted laser pointer. The goal is to point the laser at a ceiling and wall within a fixed angular workspace to continuously track live satellites for a 10-minute demo, with on-demand failover to a secondary satellite when the current target is obstructed.

### Environment & Priorities
- **ROS 2 Distro / OS:** [e.g., ROS 2 Humble / Jazzy on Ubuntu 22.04 / 24.04]
- **Robot Driver:** Official `ur_robot_driver` (`ur_type:=ur7e`), testing first with `use_mock_hardware:=true` + RViz (or URSim) before running on the physical arm.
- **Precision vs. Reliability:** Exact arc-second precision is not required. Prioritize smooth motion, zero demo-day Wi-Fi dependence, clean workspace safety clamping, and reliable switching between targets.

### Satellite Data Strategy (Offline-First)ros2 launch sat_tracker sat_tracker.launch.py   start_ur_driver:=false enable_vision:=true   start_camera:=false require_tracking:=false   dry_run_io:=true offline_only:=true
- Download **CelesTrak OMM CSV** data (`https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=csv`) and cache it locally under an explicit filename (e.g., `starlink.csv`, not `gp.php`). Only re-download if the cache is older than a configurable TTL (default 12 hours), and fall back to stale cache if offline.
- Parse with `csv.DictReader` and propagate locally in Python using `skyfield` (`EarthSatellite.from_omm`). Do **not** use legacy 2-line TLE format or live position REST APIs.

### Target ROS 2 Architecture (Package: `sat_tracker`)
Keep orbital/kinematics logic in pure-Python, ROS-free modules (`satellite_selector.py`, `kinematics_utils.py`) with `pytest` unit tests, wrapped by two decoupled ROS 2 nodes configured via `config/tracker_params.yaml`:

1. **`ephemeris_manager_node`**
   - **Two-stage filtering funnel:** On startup (and periodically), scan the cached catalog over a 20-minute lookahead window (`ts.linspace`) to build a small shortlist of satellites entering our configured local ENU bounds (`el_min/max`, `az_min/max`, handling 360°/0° North wraparound). During normal tracking, only propagate the single active satellite at 20 Hz.
   - **Target selection & failover:** When starting up, when the active satellite exits bounds, or when `/sat_tracker/obstruct_target` (`std_srvs/srv/Trigger`) is called:
     - Blacklist the obstructed NORAD ID for a configurable TTL (e.g., 120s) and enforce a 2–3s cooldown on the trigger service to prevent cascading switches.
     - Filter the shortlist for satellites currently in bounds with at least `min_remaining_arc_s` (e.g., 30s) left before exit.
     - Rank candidates: normal selection favors long remaining duration, short slews, and staying away from 90° zenith; obstruction failover strongly prefers backups at least 25° away from the obstructed pointing vector.
   - **Outputs:** Publish normalized pointing vector on `/sat_tracker/target_vector` (`geometry_msgs/msg/Vector3Stamped`, frame `enu`, zero vector if no valid target) at 20 Hz, and JSON telemetry on `/sat_tracker/status` (`std_msgs/msg/String`).
   - **Rehearsal support:** Include `use_sim_time_offset`, `sim_time_offset_s`, and `time_scale` parameters so we can fast-forward passes during testing.

2. **`pointing_controller_node`**
   - **Transforms & Kinematics:** Transform incoming ENU unit vectors into UR7e `base_link` using a calibrated room yaw offset (`base_yaw_offset_deg`). Use a singularity-free **2-DOF Alt-Az turret mode** (hold unused joints in a safe elevated posture; drive base pan and one wrist tilt joint), handle pan wraparound smoothly while keeping conservative pan limits (to accommodate future external cables), and independently enforce Az/El and joint soft limits.
   - **State Machine:** Manage `IDLE`, `SLEWING`, `TRACKING`, and `FAULT` (watchdog timeout on stale `/target_vector` or `/joint_states`). Publish the current state on `/pointing_controller/state` (`std_msgs/msg/String`).
   - **Motion & Laser I/O:** Command motion using only `scaled_joint_trajectory_controller` (`trajectory_msgs/msg/JointTrajectory` — timed smooth slews in `SLEWING`, 10–20 Hz lookahead setpoints in `TRACKING`). Control laser power via `/io_and_status_controller/set_io` (`ur_msgs/srv/SetIO`): strictly OFF in `IDLE`/`SLEWING`/`FAULT`, ON only in `TRACKING`. Include a `dry_run_io` parameter that logs laser state for mock-hardware testing.

### Future Compatibility (Do NOT Implement Now)
Later, I plan to mount a camera on the arm to detect physical obstructions (e.g., cardboard blocking the beam) and call `/sat_tracker/obstruct_target`. Do not build any vision features now—just preserve the clean decoupling (`/pointing_controller/state`, trigger cooldown, >=25° failover separation, and conservative pan limits).

### How I Want to Proceed
Let's build and verify this incrementally:
1. First, scaffold the `sat_tracker` ROS 2 package, `config/tracker_params.yaml`, and pure-Python `satellite_selector.py` + `ephemeris_manager_node.py` so I can test satellite selection and `/obstruct_target` standalone with no robot running.
2. Once that is verified, we will build `kinematics_utils.py`, `pointing_controller_node.py`, and the launch file to test against `ur_robot_driver` mock hardware in RViz.

Start with Step 1: confirm the package structure and generate the scaffolding and `ephemeris_manager_node` files.



# sat_tracker

Offline-first ROS 2 Python (`rclpy`) package for indoor UR7e laser satellite tracking. See [DESIGN.md](DESIGN.md) for a plain-language overview of how the system works.

## Package Layout

```text
106aFinal/
├── DESIGN.md
├── pytest.ini
├── requirements.txt
└── src/sat_tracker/
    ├── package.xml
    ├── setup.py / setup.cfg
    ├── config/tracker_params.yaml      # Lab location, ceiling bounds, & motion tuning
    ├── launch/sat_tracker.launch.py    # Starts UR driver (optional) + both nodes
    ├── sat_tracker/
    │   ├── satellite_selector.py       # Orbital math, CSV caching, & failover logic
    │   ├── ephemeris_manager_node.py   # ROS 2 node publishing satellite direction
    │   ├── kinematics_utils.py         # 2-DOF turret math, safety limits, & state machine
    │   ├── robotiq_gripper.py          # Robotiq port 63352 client + calibrate_gripper
    │   └── pointing_controller_node.py # ROS 2 node commanding UR7e & laser gripper
    └── test/
        ├── test_satellite_selector.py  # Unit tests (Step 1: 5 tests)
        ├── test_kinematics_utils.py    # Unit tests (Step 2: 10 tests)
        └── test_robotiq_gripper.py     # Unit tests (Gripper: 4 tests)
```

## 1. Setup, Unit Tests & Build

```bash
pip install -r requirements.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -v   # 19/19 pure-Python unit tests

source /opt/ros/humble/setup.bash
colcon build --packages-select sat_tracker
source install/setup.bash
```
*(Run `colcon build --packages-select sat_tracker && source install/setup.bash` again whenever you edit [tracker_params.yaml](src/sat_tracker/config/tracker_params.yaml) or Python files.)*

## 2. Key Commands to Run

### A. Offline Test in RViz2 (Mock Robot, 10x Fast-Forward)
Great for rehearsing passes and switches without touching the real arm:
```bash
ros2 launch sat_tracker sat_tracker.launch.py \
  ur_type:=ur7e use_mock_hardware:=true launch_rviz:=true \
  dry_run_io:=true offline_only:=true \
  use_sim_time_offset:=true sim_time_offset_s:=600.0 time_scale:=10.0
```

### B. Live Run on the Physical UR7e (Using `ur7e_utils`)
1. Enable comms with the UR7e in Terminal 1:
   ```bash
   ur7e_utils enable comms
   ros2 control list_controllers   # confirm scaled_joint_trajectory_controller is active
   ```
2. Calibrate the Robotiq gripper positions (`gripper_release_pos` and `gripper_press_pos`) before disabling `dry_run_io`:
   ```bash
   ros2 run sat_tracker calibrate_gripper
   ```
   Save the printed values into [tracker_params.yaml](src/sat_tracker/config/tracker_params.yaml) and rebuild (`colcon build --packages-select sat_tracker && source install/setup.bash`).
3. Launch `sat_tracker` without starting a duplicate UR driver (`start_ur_driver:=false`):
   ```bash
   ros2 launch sat_tracker sat_tracker.launch.py \
     start_ur_driver:=false dry_run_io:=false offline_only:=true
   ```
   *(Use `dry_run_io:=true` first to verify motion without squeezing the claw. Once bounds are verified, set the teach-pendant speed slider to `100%` during live tracking so `scaled_joint_trajectory_controller` doesn't scale down satellite speed and fall behind; `slew_max_joint_speed_deg_s` already limits slew speed in software. Set `offline_only:=false` once with internet to refresh `~/.cache/sat_tracker/starlink.csv`.)*

### C. Monitor Telemetry & Trigger Obstruction Failover
In another terminal (after `source install/setup.bash`):
```bash
# Watch controller state: IDLE -> SLEWING -> TRACKING (or FAULT on timeout)
ros2 topic echo /pointing_controller/state

# Read full satellite telemetry JSON (--full-length prevents truncation)
ros2 topic echo /sat_tracker/status --full-length

# Simulate beam obstruction -> switches to a backup satellite >= 25 deg away
ros2 service call /sat_tracker/obstruct_target std_srvs/srv/Trigger {}
```

### D. Verify Bounds & True North Manually (Optional)
With `ur7e_utils enable comms` active and only `pointing_controller_node` running:
```bash
ros2 run sat_tracker pointing_controller_node \
  --ros-args --params-file src/sat_tracker/config/tracker_params.yaml -p dry_run_io:=true
```
Publish a static ENU target vector (current calibrated half-circle: `az=211° -> 31°`, `el=50° -> 82°`, `pan=0° -> 180°`, `base_yaw_offset_deg=59.0`):
```bash
# True North at 60 deg up (pan = +31 deg)
ros2 topic pub -r 10 /sat_tracker/target_vector geometry_msgs/msg/Vector3Stamped \
  "{header: {frame_id: 'enu'}, vector: {x: 0.0, y: 0.5000, z: 0.8660}}"
```
