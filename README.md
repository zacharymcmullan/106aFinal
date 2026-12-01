I am building a ROS 2 Python (`rclpy`) project for an indoor, fixed Universal Robots **UR7e** arm with a flange-mounted laser pointer. The goal is to point the laser at a ceiling and wall within a fixed angular workspace to continuously track live satellites for a 10-minute demo, with on-demand failover to a secondary satellite when the current target is obstructed.

### Environment & Priorities
- **ROS 2 Distro / OS:** [e.g., ROS 2 Humble / Jazzy on Ubuntu 22.04 / 24.04]
- **Robot Driver:** Official `ur_robot_driver` (`ur_type:=ur7e`), testing first with `use_mock_hardware:=true` + RViz (or URSim) before running on the physical arm.
- **Precision vs. Reliability:** Exact arc-second precision is not required. Prioritize smooth motion, zero demo-day Wi-Fi dependence, clean workspace safety clamping, and reliable switching between targets.

### Satellite Data Strategy (Offline-First)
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



# sat_tracker (Step 1: Ephemeris & Target Selection)

Offline-first ROS 2 Python (`rclpy`) package for indoor UR7e laser satellite tracking.

## Package Layout

```text
106aFinal/
├── pytest.ini
├── requirements.txt
└── src/sat_tracker/
    ├── config/tracker_params.yaml
    ├── sat_tracker/
    │   ├── satellite_selector.py      # Pure-Python, ROS-free orbital & failover logic
    │   └── ephemeris_manager_node.py  # ROS 2 node publishing ENU target vectors & status
    └── test/
        └── test_satellite_selector.py # pytest unit tests
```

## Step 1 Verification (Standalone, No Robot Required)

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Pure-Python Unit Tests
```bash
pytest
```

### 3. Build the ROS 2 Package
```bash
colcon build --packages-select sat_tracker
source install/setup.bash
```

### 4. Run `ephemeris_manager_node` Standalone
```bash
ros2 run sat_tracker ephemeris_manager_node \
  --ros-args --params-file src/sat_tracker/config/tracker_params.yaml
```

To test fast-forwarding passes during rehearsal (10x speed, +600 s offset):
```bash
ros2 run sat_tracker ephemeris_manager_node \
  --ros-args --params-file src/sat_tracker/config/tracker_params.yaml \
  -p use_sim_time_offset:=true -p sim_time_offset_s:=600.0 -p time_scale:=10.0
```

### 5. Inspect Topics & Trigger Obstruction Failover
In separate terminals (after `source install/setup.bash`):
```bash
ros2 topic echo /sat_tracker/target_vector
ros2 topic echo /sat_tracker/status
ros2 service call /sat_tracker/obstruct_target std_srvs/srv/Trigger {}
```
Calling `/sat_tracker/obstruct_target` twice within `obstruct_cooldown_s` (default 2.5 s) will reject the second trigger; otherwise it blacklists the active NORAD ID for `blacklist_ttl_s` (120 s) and switches to a backup satellite preferring >= 25° separation.
