# `sat_tracker` Design Document

## 1. Project Goal
`sat_tracker` is a ROS 2 Python (`rclpy`) system for an indoor, fixed Universal Robots **UR7e** arm (`ur_robot_driver`, `ur_type:=ur7e`) equipped with a flange-mounted laser pointer. The arm points the laser onto a ceiling/wall angular workspace to continuously track live Starlink satellites for a 10-minute demo, with on-demand failover to a spatially separated backup satellite when a target is obstructed.

**Core priorities:**
- **Zero demo-day Wi-Fi dependence:** Offline-first CelesTrak OMM CSV caching and local `skyfield` propagation.
- **Smooth, safe motion:** Workspace angular clamping, zenith avoidance, conservative joint limits, and smooth trajectory slews rather than arc-second precision.
- **Clean decoupling:** Pure-Python orbital/kinematics modules verified with `pytest`, wrapped by two independent ROS 2 nodes (`ephemeris_manager_node` and `pointing_controller_node`).

---

## 2. System Architecture

The system splits **target selection** (Step 1) from **robot pointing & laser control** (Step 2) across clean ROS 2 topics and services:

```text
  CelesTrak OMM CSV
  (~/.cache/sat_tracker/starlink.csv)
          │
          ▼
┌──────────────────────────────┐        /sat_tracker/obstruct_target (Trigger)
│   ephemeris_manager_node     │◄─────── (manual call now; camera node later)
│  (wraps satellite_selector)  │
└──────┬───────────────┬───────┘
       │               │
       │ 20 Hz         │ 2 Hz (+ on switch/obstruct)
       │ Vector3Stamped│ String (JSON)
       ▼               ▼
/sat_tracker/       /sat_tracker/
target_vector          status
       │
       │  + /joint_states (JointState)
       ▼
┌──────────────────────────────┐       /pointing_controller/state
│  pointing_controller_node    │──────► (IDLE | SLEWING | TRACKING | FAULT)
│  (wraps kinematics_utils)    │
└──────┬───────────────┬───────┘
       │               │
       ▼               ▼
/scaled_joint_     /io_and_status_controller/set_io
trajectory_        (ur_msgs/SetIO: Laser ON only in TRACKING)
controller/
joint_trajectory
```

### Package Layout
```text
106aFinal/
├── DESIGN.md
├── README.md
├── pytest.ini
├── requirements.txt
└── src/sat_tracker/
    ├── package.xml
    ├── setup.py / setup.cfg
    ├── config/
    │   └── tracker_params.yaml         # Parameters for Step 1 & Step 2
    ├── launch/
    │   └── sat_tracker.launch.py       # Brings up ur_robot_driver + both nodes
    ├── sat_tracker/
    │   ├── satellite_selector.py       # Pure-Python orbital & failover logic
    │   ├── ephemeris_manager_node.py   # ROS 2 Step 1 node
    │   ├── kinematics_utils.py         # Pure-Python UR7e turret IK & state machine
    │   └── pointing_controller_node.py # ROS 2 Step 2 node
    └── test/
        ├── test_satellite_selector.py  # Pure-Python Step 1 unit tests
        └── test_kinematics_utils.py    # Pure-Python Step 2 unit tests
```

---

## 3. What Has Been Accomplished (Step 1: Ephemeris & Target Selection)

### 3.1 Offline-First Ephemeris Caching & Propagation
Implemented in [satellite_selector.py](src/sat_tracker/sat_tracker/satellite_selector.py):
- **CSV cache management (`ensure_omm_csv`):** Downloads CelesTrak Starlink OMM CSV data (`celestrak_url`) to `~/.cache/sat_tracker/starlink.csv` only if missing or older than `cache_ttl_hours` (default `12.0` h).
- **Atomic writes & validation (`_validate_omm_csv_bytes`):** Verifies `NORAD_CAT_ID` and `MEAN_MOTION` headers and at least one data row before atomically replacing the cache via a `.tmp` file.
- **Offline resilience:** Supports `offline_only:=true` (`offline_cache`) and automatically falls back to an existing stale cache (`stale_cache_fallback`) if CelesTrak is unreachable.
- **Zero-network propagation (`create_offline_timescale`, `load_omm_catalog`):** Uses `load.timescale(builtin=True)` and `EarthSatellite.from_omm(ts, row)` via `csv.DictReader`—no legacy 2-line TLEs or live position APIs.

### 3.2 Workspace Bounds with North Wraparound
`WorkspaceBounds` models the fixed ceiling/wall pointing region in local **ENU** (East-North-Up) azimuth and elevation:
- Default bounds: `el=[20.0°, 82.0°]`, `az=[310.0°, 50.0°]`.
- Handles azimuth intervals that wrap across `360° / 0°` North as well as standard `[az_min, az_max]` and full `360°` intervals.
- Provides both scalar (`contains`) and vectorized NumPy (`contains_array`) checks.

### 3.3 Two-Stage Filtering Funnel (Fast 20 Hz Loop)
To avoid propagating thousands of satellites on every 20 Hz tick, `TargetManager` separates slow catalog scanning from fast active tracking:
1. **Stage 1 — Lookahead Shortlist (`build_shortlist`):**
   - Runs at startup and refreshes asynchronously in a background daemon thread every `shortlist_refresh_interval_s` (`120.0` s) or half a lookahead window in sim time.
   - Samples the full catalog across `lookahead_window_s` (`1200.0` s / 20 min) at `lookahead_samples` (`61`, ~20 s resolution) and retains only satellites that enter `WorkspaceBounds`.
2. **Stage 2 — 20 Hz Active Tracking (`TargetManager.step`):**
   - During normal tracking, propagates **only the single active satellite** (`observe_satellite`), keeping CPU overhead minimal.
   - Only scans and ranks the shortlist (`select_best_candidate`) on startup, when the active target leaves bounds, if it is invalidated, or on obstruction failover. Empty scans are rate-limited (`empty_rescan_interval_s: 1.0` s).

### 3.4 Target Ranking & Obstruction Failover
When selecting or switching targets (`estimate_remaining_arc`, `score_candidate`, `TargetManager.handle_obstruct`):
- **Eligibility filter:** Candidates must currently be inside bounds and have at least `min_remaining_arc_s` (`30.0` s) remaining before exiting (sampled every `5.0` s up to `600.0` s).
- **Normal scoring:** Balances longer remaining pass duration (`+1.0`), shorter angular slew from current pointing (`-0.5`), and a zenith penalty above `zenith_avoidance_deg` (`75.0°`, `-0.5`) to avoid high-rate turret singularities near `90°`.
- **Obstruction failover (`/sat_tracker/obstruct_target`):**
  - Enforces a real-time monotonic cooldown (`obstruct_cooldown_s: 2.5` s) to prevent cascading switches from repeated triggers.
  - Blacklists the obstructed NORAD ID for `blacklist_ttl_s` (`120.0` s in sim time).
  - Applies a `+10.0` tier bonus plus weighted angular separation (`weight_failover_separation: 2.0`) so backups at least `failover_min_separation_deg` (`25.0°`) away from the obstructed ENU vector strongly outrank nearby satellites.

### 3.5 Ephemeris ROS 2 Node & Rehearsal Time-Warp
Implemented in [ephemeris_manager_node.py](src/sat_tracker/sat_tracker/ephemeris_manager_node.py) and configured in [tracker_params.yaml](src/sat_tracker/config/tracker_params.yaml):
- **Thread safety:** A `threading.Lock` guards `TargetManager` across the 20 Hz timer, `/sat_tracker/obstruct_target` service callback, and background shortlist refresh thread.
- **Topics & Service:**
  - `/sat_tracker/target_vector` (`geometry_msgs/msg/Vector3Stamped`, `frame_id: "enu"`, 20 Hz; publishes `(0, 0, 0)` if no valid target is in bounds).
  - `/sat_tracker/status` (`std_msgs/msg/String`, JSON telemetry at 2 Hz plus immediate publish on target switches and obstructions).
  - `/sat_tracker/obstruct_target` (`std_srvs/srv/Trigger`).
- **Rehearsal time-warp:** `use_sim_time_offset`, `sim_time_offset_s`, and `time_scale` let tests jump ahead and fast-forward satellite passes while keeping `obstruct_cooldown_s` on real wall-clock monotonic time.

---

## 4. What Has Been Accomplished (Step 2: Pointing Controller & Launch)

### 4.1 2-DOF Alt-Az Turret Kinematics & Safety Clamping
Implemented in [kinematics_utils.py](src/sat_tracker/sat_tracker/kinematics_utils.py):
- **ENU-to-`base_link` transform (`enu_to_base_link`):** Rotates incoming ENU unit vectors by `-base_yaw_offset_deg` around `+Z`, where `base_yaw_offset_deg` is the CCW yaw angle of UR7e `base_link +X` measured from ENU East.
- **Independent Az/El workspace clamping (`clamp_az_el`):** Enforces `az_min/max_deg` (with 360°/0° North wraparound) and `el_min/max_deg` independently of `ephemeris_manager_node`, snapping out-of-bounds angles to the nearest boundary.
- **Singularity-free 2-DOF turret posture (`solve_turret_ik`):**
  - Holds unused joints in a safe elevated turret posture (`shoulder_lift_joint = -90°`, `elbow_joint = +90°`, `wrist_2_joint = +90°`, `wrist_3_joint = 0°`), keeping the upper arm vertical and forearm elevated.
  - Drives `shoulder_pan_joint = atan2(y_base, x_base)` and `wrist_1_joint = -elevation_rad`.
  - Verified against exact UR5e/UR7e DH forward kinematics (`ur7e_tool0_z_in_base`) to `< 1e-6°` pointing error across the workspace.
- **Smooth pan wraparound & conservative joint limits (`select_nearest_pan_rad`):** Evaluates `±2π` equivalents inside `[pan_min_deg, pan_max_deg]` (`[-160°, 160°]`) to pick the shortest move from `current_pan_rad`, and clamps `tilt` to `[tilt_min_deg, tilt_max_deg]` (`[-85°, 5°]`) to protect external wiring.

### 4.2 State Machine, Watchdog & Laser Gating
Implemented in `PointingStateMachine` ([kinematics_utils.py](src/sat_tracker/sat_tracker/kinematics_utils.py)) and wrapped by [pointing_controller_node.py](src/sat_tracker/sat_tracker/pointing_controller_node.py):
- **States published on `/pointing_controller/state` (`std_msgs/msg/String`):**
  - `IDLE`: Waiting for initial `/joint_states` or `/sat_tracker/target_vector`, or receiving zero target vector `(0, 0, 0)`. Laser **OFF**.
  - `SLEWING`: Moves smoothly to the target at `<= slew_max_joint_speed_deg_s` (`45.0 deg/s`) via timed `JointTrajectory` messages until all 6 joints settle within `slew_settle_tolerance_deg` (`1.0°`). Laser **OFF**.
  - `TRACKING`: Streams 20 Hz velocity-populated lookahead `JointTrajectory` setpoints (`tracking_lookahead_s: 0.10 s`) to `/scaled_joint_trajectory_controller/joint_trajectory`. Laser **ON**. If an obstruction failover jumps the desired target by `> slew_switch_threshold_deg` (`5.0°`), immediately drops to `SLEWING` with laser **OFF**.
  - `FAULT`: Triggered if `/joint_states` or `/sat_tracker/target_vector` goes stale beyond `watchdog_timeout_s` (`0.5 s`). Immediately turns laser **OFF** and halts trajectory publishing; automatically recovers via `IDLE`/`SLEWING` when fresh streams resume.
- **Joint ordering & laser I/O:** Reorders incoming `/joint_states` dynamically into `UR_JOINT_NAMES` order (`extract_ordered_joints`). Controls laser power via `/io_and_status_controller/set_io` (`ur_msgs/srv/SetIO`), with `dry_run_io: true` logging mode for mock-hardware testing and best-effort shutoff on node shutdown.

### 4.3 Full-Stack Launch & Verification
- **Launch file ([sat_tracker.launch.py](src/sat_tracker/launch/sat_tracker.launch.py)):** Starts `ur_robot_driver/launch/ur_control.launch.py` (`ur_type:=ur7e`, `initial_joint_controller:=scaled_joint_trajectory_controller`, forwarding both `use_fake_hardware`/`fake_sensor_commands` for ROS 2 Humble and `use_mock_hardware` for newer distros), `ephemeris_manager_node`, and `pointing_controller_node`.
- **Unit tests:** **11/11** `pytest` tests passing across [test_satellite_selector.py](src/sat_tracker/test/test_satellite_selector.py) (5 tests) and [test_kinematics_utils.py](src/sat_tracker/test/test_kinematics_utils.py) (6 tests, including FK/IK consistency, clamping, pan wraparound, and `PointingStateMachine` transitions).
- **ROS 2 mock-hardware verification:** Verified `ephemeris_manager_node` + `pointing_controller_node` + `ur_robot_driver` (`ur7e`, fake hardware + RViz) on ROS 2 Humble.

---

## 5. Future Work (Out of Scope Now) & Pre-Hardware Checklist
- **Future camera integration:** Add an arm-mounted camera node to detect physical beam obstructions and call `/sat_tracker/obstruct_target` (relies on existing `2.5 s` trigger cooldown, `>= 25°` failover separation, conservative pan limits, and `/pointing_controller/state`).
- **Before running on physical UR7e (`use_mock_hardware:=false`):**
  1. Calibrate `observer_lat_deg`, `observer_lon_deg`, `observer_elevation_m`, and `base_yaw_offset_deg` in [tracker_params.yaml](src/sat_tracker/config/tracker_params.yaml).
  2. Confirm `az_min/max_deg`, `el_min/max_deg`, `pan_min/max_deg`, and `tilt_min/max_deg` against physical room/cable clearances.
  3. Refresh `~/.cache/sat_tracker/starlink.csv` with internet once, then run with `offline_only:=true`.
  4. Test with `dry_run_io:=true` and low pendant speed slider before enabling `dry_run_io:=false`.
