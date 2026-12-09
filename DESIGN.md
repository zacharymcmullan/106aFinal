# `sat_tracker` Design Document

## 1. What This Project Does
`sat_tracker` turns a Universal Robots **UR7e** arm with a laser pointer on its wrist into an automated **satellite-tracking turret**. For a 10-minute indoor demo, it aims the laser onto a safe half-circle on the ceiling to follow real Starlink satellites overhead. If someone blocks the beam (an obstruction), a single service call switches to a different satellite at least `25°` away.

**Core design goals:**
- **Works with zero Wi-Fi on demo day:** Downloads Starlink orbital data once to a local file (`starlink.csv`) and computes satellite positions locally on the compu# 5. Monitor state, status, & trigger obstruction failover (separate terminal)
ros2 topic echo /pointing_controller/statarget std_srvs/srv/Trigger {}
# 6. Monitor state, status, & trigger obstruction failover (separate terminal)
ros2 topic echo /pointing_controller/state
ros2 topic echo /sat_tracker/status --full-length
ros2 service call /sat_tracker/obstruct_target std_srvs/srv/Trigger {}
ter.
- **Smooth, safe robot motion:** Keeps the robot inside a calibrated ceiling half-circle (`pan: 0° -> 180°`, `el: 50° -> 82°`), uses smooth trajectory splines instead of jerky step commands, and disables the laser whenever the robot is idle, slewing, or faulted.
- **Modular ROS 2 architecture:** Separates "which satellite to point at" from "how the robot moves" so each part can be tested independently.

---

## 2. How the System Fits Together

Think of the system as two ROS 2 nodes talking over one topic:

```text
  Cached Starlink File
  (~/.cache/sat_tracker/starlink.csv)
          │
          ▼
┌──────────────────────────────┐        /sat_tracker/obstruct_target (Trigger)
│   1. ephemeris_manager_node  │◄─────── (manual call now; camera node later)
│   "Where is the satellite?"  │
└──────┬───────────────┬───────┘
       │               │
       │ 20 Hz         │ 2 Hz (+ on switches)
       │ Target vector │ JSON status
       ▼               ▼
/sat_tracker/       /sat_tracker/
target_vector          status
       │
       │  + /joint_states (from UR7e driver)
       ▼
┌──────────────────────────────┐       /pointing_controller/state
│  2. pointing_controller_node │──────► (IDLE | SLEWING | TRACKING | FAULT)
│   "How should the UR7e move?"│
└──────┬───────────────┬───────┘
       │               │
       ▼               ▼
/scaled_joint_     Robotiq socket (port 63352) / SetIO
trajectory_        (Gripper squeezes only in TRACKING;
controller/         slightly opens otherwise)
joint_trajectory
```

### Files in the Package
```text
106aFinal/
├── DESIGN.md                         # This overview
├── README.md                         # Quick-start & testing commands
├── pytest.ini                        # Unit test configuration
├── requirements.txt                  # Python libraries (skyfield, numpy, pytest)
└── src/sat_tracker/
    ├── package.xml / setup.py        # ROS 2 package definition
    ├── config/
    │   └── tracker_params.yaml       # Lab coordinates, ceiling bounds, & gripper tuning
    ├── launch/
    │   └── sat_tracker.launch.py     # Starts UR7e driver (optional) + both nodes
    ├── sat_tracker/
    │   ├── satellite_selector.py     # Orbital math, caching, & backup selection
    │   ├── ephemeris_manager_node.py # ROS 2 node publishing satellite direction
    │   ├── kinematics_utils.py       # 2-DOF turret math, safety limits, & state machine
    │   ├── robotiq_gripper.py        # Non-blocking Robotiq port 63352 client + calibrator
    │   └── pointing_controller_node.py # ROS 2 node commanding UR7e & laser gripper
    └── test/
        ├── test_satellite_selector.py # Tests for orbital math & failover
        ├── test_kinematics_utils.py   # Tests for kinematics, limits, & smooth motion
        └── test_robotiq_gripper.py    # Tests for Robotiq socket command formatting
```

---

## 3. Part 1: Satellite Selection (`ephemeris_manager_node`)

1. **Offline-first satellite data:**
   - Downloads CelesTrak Starlink orbital data (OMM CSV format) to `~/.cache/sat_tracker/starlink.csv` and only refreshes it every `12` hours.
   - If offline, it falls back to the saved file (`offline_only:=true` skips network checks completely).
   - Propagates orbits locally using the `skyfield` library—no live web APIs needed.
2. **Fast two-stage filtering:**
   - *Slow scan (background):* Checks all ~11,000 Starlink satellites over the next 20 minutes and keeps a small shortlist of satellites that pass through the room's ceiling window.
   - *Fast loop (20 Hz):* Tracks only the single active satellite to keep CPU load tiny, publishing its 3D ENU (East-North-Up) direction vector on `/sat_tracker/target_vector`.
3. **Smart target ranking & obstruction failover:**
   - Picks satellites inside the ceiling bounds with at least `30 s` remaining, preferring longer passes and avoiding straight-up (`> 75°`) overhead passes where the base joint has to spin quickly.
   - Calling `/sat_tracker/obstruct_target` blacklists the current satellite for `120 s`, enforces a `2.5 s` cooldown to ignore double-triggers, and prefers a backup at least `25°` away.
4. **Rehearsal time-warp:**
   - `use_sim_time_offset`, `sim_time_offset_s`, and `time_scale` let you fast-forward satellite passes during testing without waiting in real time.

---

## 4. Part 2: Robot Control & Motion Smoothing (`pointing_controller_node`)

### 4.1 2-DOF Ceiling Turret Mode
Instead of solving full 6-DOF inverse kinematics (which can hit singularities or twist cables), the UR7e operates like a pan-tilt camera mount:
- **4 joints stay fixed in a safe elevated posture:** `shoulder_lift = -90°` (upper arm straight up), `elbow = +90°` (forearm horizontal), `wrist_2 = +90°`, `wrist_3 = 0°`.
- **2 joints aim the laser:** `shoulder_pan_joint` rotates left/right (`az`) and `wrist_1_joint` tilts up/down (`el = -wrist_1`).
- **Room alignment (`base_yaw_offset_deg`):** Converts sky compass directions (North/East/Up) into the robot base's local coordinate frame.

### 4.2 Calibrated Ceiling Half-Circle ([tracker_params.yaml](src/sat_tracker/config/tracker_params.yaml))
Calibrated for the **UC Berkeley EECS 106A lab** (`37.87493° N, 122.25783° W, 102.7 m`, `base_yaw_offset_deg: 59.0`):
- **Ceiling half-circle:** Elevation `50° -> 82°` (keeps the beam on the ceiling, clear of walls and straight-up zenith) and Azimuth `211° -> 31°` (sweeping through North).
- **Double safety enforcement:** Both `ephemeris_manager_node` and `pointing_controller_node` enforce these Az/El limits independently, and `pointing_controller_node` clamps `shoulder_pan_joint` to `[0°, 180°]` and `wrist_1_joint` to `[-85°, 5°]`.

### 4.3 Four-State Safety Machine (`/pointing_controller/state`)
- **`IDLE`**: Waiting for robot joint feedback / satellite target, or no satellite in bounds. Laser **OFF**.
- **`SLEWING`**: Moving smoothly to a newly acquired satellite at up to `25 deg/s` until all joints settle within `1.0°`. Laser **OFF**.
- **`TRACKING`**: Following the satellite across the ceiling. Laser **ON** (or logged via `dry_run_io:=true`). If a new satellite is picked > `5°` away, immediately drops back to `SLEWING` (laser **OFF**).
- **`FAULT`**: Triggered if `/joint_states` or `/sat_tracker/target_vector` stops updating for more than `1.5 s`. Immediately shuts the laser **OFF** and stops commanding motion until data resumes.

### 4.4 How Motion Was Smoothed (Eliminating Jerkiness)
Early testing showed micro-stuttering during both `TRACKING` and `SLEWING`. Three fixes resolved this:
1. **Single-shot `SLEWING`:** `SLEWING` sends **one** trajectory and lets `scaled_joint_trajectory_controller` finish smoothly, only re-issuing if the target jumps by `> 15°` (e.g., obstruction switch) or `0.5 s` after the expected slew duration expires.
2. **Smooth 3D angular-velocity estimation:** When a fresh `/sat_tracker/target_vector` arrives (using message timestamps and ignoring `< 0.02 s` bursts), the controller estimates the satellite's 3D angular velocity in ENU space and smooths it with a low-pass filter, preventing velocity spikes.
3. **Continuous multi-point `TRACKING` splines:** Safety and watchdog checks run at `20 Hz`, while `TRACKING` predicts the satellite's curved path over the next `3.0 s` (`6` waypoints spaced `0.5 s` apart via Rodrigues' great-circle rotation) and sends **one continuous multi-point spline** every `2.0 s` (`tracking_replan_interval_s: 2.0`), or earlier only if error exceeds `1.5°`. That avoids interrupting `scaled_joint_trajectory_controller` at 2–20 Hz. *(Tip: keep the teach-pendant speed slider at `100%` during `1x` tracking so `scaled_joint_trajectory_controller` matches true satellite speed without falling behind; software limits already cap slew speed.)*

---

## 5. Key Commands to Run

```bash
# 1. Run pure-Python unit tests (19/19 tests)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -v
e
ros2 topic echo /sat_tracker/status --full-length
ros2 service call /sat_tracker/obstruct_t
# 2. Build & source after any config or code edit
colcon build --packages-select sat_tracker
source install/setup.bash

# 3. Calibrate Robotiq gripper release/press positions (after `ur7e_utils enable comms`)
ros2 run sat_tracker calibrate_gripper

# 4. Offline simulation in RViz2 (10x fast-forward, no real robot)
ros2 launch sat_tracker sat_tracker.launch.py \
  ur_type:=ur7e use_mock_hardware:=true launch_rviz:=true \
  dry_run_io:=true offline_only:=true \
  use_sim_time_offset:=true sim_time_offset_s:=600.0 time_scale:=10.0

# 5. Live run on the physical UR7e (after `ur7e_utils enable comms`)
ros2 launch sat_tracker sat_tracker.launch.py \
  start_ur_driver:=false dry_run_io:=false offline_only:=true

# 5. Monitor state, status, & trigger obstruction failover (separate terminal)
ros2 topic echo /pointing_controller/statarget std_srvs/srv/Trigger {}
# 6. Monitor state, status, & trigger obstruction failover (separate terminal)
ros2 topic echo /pointing_controller/state
ros2 topic echo /sat_tracker/status --full-length
ros2 service call /sat_tracker/obstruct_target std_srvs/srv/Trigger {}
```

*(Future work: mount a camera on the arm to call `/sat_tracker/obstruct_target` automatically when the beam is blocked.)*
