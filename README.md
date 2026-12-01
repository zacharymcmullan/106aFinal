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
