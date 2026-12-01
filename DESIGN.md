# `sat_tracker` Design Document

## 1. Project Goal
`sat_tracker` is a ROS 2 Python (`rclpy`) system for an indoor, fixed Universal Robots **UR7e** arm (`ur_robot_driver`, `ur_type:=ur7e`) equipped with a flange-mounted laser pointer. The arm points the laser onto a ceiling/wall angular workspace to continuously track live Starlink satellites for a 10-minute demo, with on-demand failover to a spatially separated backup satellite when a target is obstructed.

**Core priorities:**
- **Zero demo-day Wi-Fi dependence:** Offline-first CelesTrak OMM CSV caching and local `skyfield` propagation.
- **Smooth, safe motion:** Workspace angular clamping, zenith avoidance, conservative joint limits, and smooth trajectory slews rather than arc-second precision.
- **Clean decoupling:** Pure-Python orbital/kinematics modules verified with `pytest`, wrapped by two independent ROS 2 nodes (`ephemeris_manager_node` and `pointing_controller_node`).

---

## 2. System Architecture

The system splits **target selection** (Step 1, implemented) from **robot pointing & laser control** (Step 2, planned) across simple ROS 2 topics and services:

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
       │  [Step 2 - Planned]
       ▼
┌──────────────────────────────┐       /pointing_controller/state
│  pointing_controller_node    │──────► (IDLE | SLEWING | TRACKING | FAULT)
│  (wraps kinematics_utils)    │
└──────┬───────────────┬───────┘
       │               │
       ▼               ▼
scaled_joint_      /io_and_status_controller/set_io
trajectory_        (Laser ON only in TRACKING)
controller
```

### Package Layout (Current)
```text
106aFinal/
├── DESIGN.md
├── pytest.ini
├── requirements.txt
└── src/sat_tracker/
    ├── package.xml
    ├── setup.py / setup.cfg
    ├── config/
    │   └── tracker_params.yaml         # Parameters for Step 1 & Step 2
    ├── sat_tracker/
    │   ├── satellite_selector.py       # Pure-Python orbital & failover logic
    │   └── ephemeris_manager_node.py   # ROS 2 Step 1 node
    └── test/
        └── test_satellite_selector.py  # Pure-Python unit tests
```

---

## 3. What Has Been Accomplished (Step 1)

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

### 3.5 ROS 2 Node, Telemetry, and Rehearsal Time-Warp
Implemented in [ephemeris_manager_node.py](src/sat_tracker/sat_tracker/ephemeris_manager_node.py) and configured in [tracker_params.yaml](src/sat_tracker/config/tracker_params.yaml):
- **Thread safety:** A `threading.Lock` guards `TargetManager` across the 20 Hz timer, `/sat_tracker/obstruct_target` service callback, and background shortlist refresh thread.
- **Topics & Service:**
  - `/sat_tracker/target_vector` (`geometry_msgs/msg/Vector3Stamped`, `frame_id: "enu"`, 20 Hz; publishes `(0, 0, 0)` if no valid target is in bounds).
  - `/sat_tracker/status` (`std_msgs/msg/String`, JSON telemetry at 2 Hz plus immediate publish on target switches and obstructions).
  - `/sat_tracker/obstruct_target` (`std_srvs/srv/Trigger`).
- **Rehearsal time-warp:** `use_sim_time_offset`, `sim_time_offset_s`, and `time_scale` let tests jump ahead and fast-forward satellite passes while keeping `obstruct_cooldown_s` on real wall-clock monotonic time.

### 3.6 Verification Completed
- **Unit tests ([test_satellite_selector.py](src/sat_tracker/test/test_satellite_selector.py)):** 5/5 `pytest` tests passing, covering ENU/angular math, azimuth wraparound bounds, OMM CSV caching + offline stale fallback, failover separation scoring, and `TargetManager` blacklist TTL + cooldown enforcement.
- **Standalone ROS 2 verification:** Built `sat_tracker` with `colcon build`, ran `ephemeris_manager_node`, and verified 20 Hz `/sat_tracker/target_vector` output, full JSON `/sat_tracker/status` telemetry, and `/sat_tracker/obstruct_target` failover + cooldown behavior.

---

## 4. Next Steps (Step 2 & Future)

### Step 2: Pointing Controller & Mock-Hardware Launch (Next)
Parameter placeholders for `pointing_controller_node` are already defined in [tracker_params.yaml](src/sat_tracker/config/tracker_params.yaml) and ROS dependencies (`trajectory_msgs`, `sensor_msgs`, `ur_msgs`) are declared in [package.xml](src/sat_tracker/package.xml):
1. **`kinematics_utils.py` + `pytest` tests:**
   - Rotate ENU target vectors into UR7e `base_link` using `base_yaw_offset_deg`.
   - Map targets to singularity-free **2-DOF Alt-Az turret** pan/tilt joint angles (holding unused joints in a safe elevated posture), smooth pan wraparound within `pan_min/max_deg` (`[-160°, 160°]`), and independent Az/El + joint soft-limit clamping (`tilt: [-85°, 5°]`).
2. **`pointing_controller_node.py`:**
   - State machine (`IDLE`, `SLEWING`, `TRACKING`, `FAULT` on `0.5` s watchdog timeout for stale `/sat_tracker/target_vector` or `/joint_states`) published on `/pointing_controller/state`.
   - Trajectory streaming to `scaled_joint_trajectory_controller` (`trajectory_msgs/msg/JointTrajectory`).
   - Laser gating via `/io_and_status_controller/set_io` (`ur_msgs/srv/SetIO`, ON only in `TRACKING`, with `dry_run_io: true` for mock testing).
3. **Launch file:** Bring up `ephemeris_manager_node` + `pointing_controller_node` alongside `ur_robot_driver` (`ur_type:=ur7e`, `use_mock_hardware:=true`) and RViz.

### Future (Out of Scope Now)
- Arm-mounted camera node to detect physical beam obstructions and call `/sat_tracker/obstruct_target`, relying on the existing cooldown, `>= 25°` failover separation, conservative pan limits, and `/pointing_controller/state` decoupling.
