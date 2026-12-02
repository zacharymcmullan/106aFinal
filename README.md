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



# sat_tracker

Offline-first ROS 2 Python (`rclpy`) package for indoor UR7e laser satellite tracking (Step 1: Ephemeris & Target Selection + Step 2: 2-DOF Turret Pointing Controller).

## Package Layout

```text
106aFinal/
├── DESIGN.md
├── pytest.ini
├── requirements.txt
└── src/sat_tracker/
    ├── package.xml
    ├── setup.py / setup.cfg
    ├── config/tracker_params.yaml
    ├── launch/sat_tracker.launch.py
    ├── sat_tracker/
    │   ├── satellite_selector.py       # Pure-Python orbital & failover logic
    │   ├── ephemeris_manager_node.py   # ROS 2 node publishing ENU vectors & status
    │   ├── kinematics_utils.py         # Pure-Python UR7e turret IK & state machine
    │   └── pointing_controller_node.py # ROS 2 node driving UR7e trajectories & SetIO
    └── test/
        ├── test_satellite_selector.py  # pytest unit tests (Step 1)
        └── test_kinematics_utils.py    # pytest unit tests (Step 2)
```

## 1. Install Dependencies & Run Unit Tests

```bash
pip install -r requirements.txt
pytest -v
```
*(If ROS 2 `launch_testing` is on `PYTHONPATH` and conflicts with your `pytest` version, run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -v` or `pip install "pytest>=7.0,<8.0"`.)*

## 2. Build the ROS 2 Package

```bash
source /opt/ros/<distro>/setup.bash   # e.g. humble or jazzy
colcon build --packages-select sat_tracker
source install/setup.bash
```

## 3. Step 1 Verification (Standalone, No Robot Required)

Run `ephemeris_manager_node` standalone (add `-p use_sim_time_offset:=true -p sim_time_offset_s:=600.0 -p time_scale:=10.0` to fast-forward passes during rehearsal):
```bash
ros2 run sat_tracker ephemeris_manager_node \
  --ros-args --params-file src/sat_tracker/config/tracker_params.yaml
```

In separate terminals (after `source install/setup.bash`):
```bash
ros2 topic hz /sat_tracker/target_vector
ros2 topic echo /sat_tracker/status --full-length
ros2 service call /sat_tracker/obstruct_target std_srvs/srv/Trigger {}
```
- Calling `/sat_tracker/obstruct_target` twice within `obstruct_cooldown_s` (`2.5 s`) rejects the second call; otherwise it blacklists the active NORAD ID for `blacklist_ttl_s` (`120 s`) and switches to a backup preferring `>= 25°` separation.
- Once `~/.cache/sat_tracker/starlink.csv` is populated, pass `-p offline_only:=true` to verify zero-network operation (`cache_source: "offline_cache"`).

## 4. Step 2 Verification (Full Stack with Mock UR7e + RViz)

Launch `ur_robot_driver` (fake/mock hardware + RViz), `ephemeris_manager_node`, and `pointing_controller_node` together:
```bash
ros2 launch sat_tracker sat_tracker.launch.py \
  ur_type:=ur7e \
  use_mock_hardware:=true \
  launch_rviz:=true \
  dry_run_io:=true \
  use_sim_time_offset:=true \
  sim_time_offset_s:=600.0 \
  time_scale:=10.0
```
*(Pass `ur_type:=ur5e` if your installed `ur_robot_driver` does not yet include `ur7e`.)*

In separate terminals:
```bash
ros2 control list_controllers
ros2 topic echo /pointing_controller/state
ros2 topic hz /scaled_joint_trajectory_controller/joint_trajectory
ros2 service call /sat_tracker/obstruct_target std_srvs/srv/Trigger {}
```
**What to verify:**
- `scaled_joint_trajectory_controller` and `joint_state_broadcaster` are `active`.
- On startup, `/pointing_controller/state` moves `IDLE -> SLEWING` (arm lifts into upright turret posture, `Laser [DRY-RUN] -> OFF`) and then `TRACKING` (`Laser [DRY-RUN] -> ON`).
- Calling `/sat_tracker/obstruct_target` immediately drops the controller to `SLEWING` (`Laser [DRY-RUN] -> OFF`), slews smoothly to the new satellite in RViz, and returns to `TRACKING` (`Laser [DRY-RUN] -> ON`).
- Stopping `ephemeris_manager_node` triggers `FAULT` within `watchdog_timeout_s` (`0.5 s`) with laser `OFF`, and restarting it recovers cleanly via `SLEWING -> TRACKING`.
