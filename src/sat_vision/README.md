t comman# Satellite Tracking Vision System (`sat_vision`)

## Overview

The `sat_vision` ROS 2 package provides a camera-based obstacle detection and localization pipeline for the satellite tracking project.

Its purpose is to detect physical obstacles (cardboard / paper clouds) that block the laser's line of sight to a tracked satellite. When an obstruction is confirmed, the vision system asks the existing `sat_tracker` package for a new satellite target.

The vision system uses a wrist-mounted Intel RealSense D435i camera on the UR7e robot, facing the same direction as the flange (and the laser).

## 1. System Architecture

The project uses two modular ROS 2 packages:

- **`sat_tracker`**: Handles satellite tracking, target selection, satellite propagation, and robot pointing control.
- **`sat_vision`**: Handles camera input, obstacle detection, depth processing, and geometric obstruction checks.

The packages communicate only through ROS 2 topics, services and TF. Neither imports the other's Python modules.

### Processing pipeline

1. Capture RGB and depth images from the RealSense camera.
2. Detect cloud-like objects in the RGB image using HSV color segmentation → a 2D polygon.
3. Extract the aligned depth pixels inside that polygon.
4. Fit a plane to them and lift the polygon onto it → a flat 3D polygon in the camera frame.
5. Transform the polygon into the robot's `base_link` frame (TF2, at the image's timestamp).
6. Model the laser as a 3D ray: the origin of `laser_link` and its +Z axis.
7. Test whether the ray passes through the polygon (with a safety margin).
8. After several consecutive hits while tracking, call `/sat_tracker/obstruct_target`.

### Nodes and topics

```text
realsense2_camera ──RGB──► cloud_detector_node ──/sky_vision/cloud (2D polygon, JSON)──┐
        │                                                                              ▼
        └──aligned depth + camera_info──────────────────────────────► depth_processor_node
                                                                               │
                         /sky_vision/obstacle_3d (plane + 3D polygon in camera_color_optical_frame)
                                                                               ▼
static_tf_node ──TF──► ┌────────────────────────────────────────┐ ◄── /pointing_controller/state
UR driver ─────TF──►   │        obstruction_checker_node        │
                       │ TF → base_link, ray vs polygon, debounce│
                       └───────────────────┬────────────────────┘
                                           ▼
                    /sat_tracker/obstruct_target (std_srvs/Trigger) ──► sat_tracker switches satellite
```

### TF tree

Each mount is described once, relative to the flange. tf2 chains these together, so the camera→laser transform never has to be written by hand:

```text
base_link
  └─ … wrist_3_link ─ flange ─ tool0      ← UR driver (robot_state_publisher, from /joint_states)
                                 ├─ camera_link                  ← static_tf_node (PLACEHOLDER values)
                                 │    └─ camera_color_optical_frame  ← realsense2_camera
                                 └─ laser_link                   ← static_tf_node (PLACEHOLDER values)
```

`tool0` +Z points straight out of the flange. It has the same origin and axes as `wrist_3_link`, and it is the axis `sat_tracker`'s turret IK aims at the satellite. With zero laser offsets, `laser_link` is exactly that beam.

## 2. Package Structure

```text
sat_vision/
├── package.xml / setup.py / setup.cfg
├── README.md
├── config/
│   └── vision_params.yaml           # All tunable values, including PLACEHOLDER mount offsets
├── launch/
│   └── sat_vision.launch.py         # Static TF + detector + depth processor + checker (+ camera)
├── sat_vision/
│   ├── cloud_detector.py            # Pure Python: HSV segmentation → polygon
│   ├── cloud_detector_node.py       # ROS wrapper
│   ├── depth_utils.py               # Pure Python: polygon + depth → plane + 3D polygon
│   ├── depth_processor_node.py      # ROS wrapper (+ RViz point cloud and outline)
│   ├── obstruction_geometry.py      # Pure Python: transforms, plane fit, ray vs polygon
│   ├── obstruction_checker_node.py  # ROS: TF, gating, debounce, service call
│   ├── static_tf_node.py            # ROS: tool0 → camera_link and tool0 → laser_link
│   └── depth.py                     # Older bbox depth helper (no longer used)
└── test/
    ├── test_obstruction_geometry.py # Unit tests (pure Python)
    ├── test_depth_utils.py          # Unit tests on synthetic depth images
    └── test_copyright.py, test_flake8.py, test_pep257.py   # ament linters (need ROS)
```

As in `sat_tracker`, the math lives in ROS-free modules with unit tests, and the `*_node.py` files are thin wrappers.

## 3. Components

### A. RGB Cloud Detection

Files: `cloud_detector.py`, `cloud_detector_node.py`

The detector uses HSV color segmentation and OpenCV contour processing to find the largest blob in range. The current thresholds detect black paper (`v_max: 90`).

It:
- Converts RGB images into HSV.
- Applies configurable color thresholds.
- Cleans the mask with morphological operations.
- Keeps the largest contour that is above `min_area_frac`.
- Outputs a normalized bounding box, centroid and simplified polygon (`poly_epsilon_frac`).

Subscribes to `/camera/camera/color/image_raw` and publishes JSON on `/sky_vision/cloud`:

| Field | Description |
|---|---|
| `stamp` | Source image timestamp (s) |
| `frame_id` | Camera frame |
| `width`, `height` | Image dimensions |
| `detected` | Detection state |
| `cx`, `cy` | Normalized centroid |
| `area_frac` | Fraction of image occupied by detected region |
| `bbox` | Normalized bounding box |
| `polygon` | Normalized contour coordinates |
| `proc_ms` | Processing time |

An annotated debug image is published on `/sky_vision/debug_image` (about 5 Hz). HSV and image-processing parameters can be changed live with `ros2 param set /cloud_detector_node <name> <value>`.

### B. Depth Camera Configuration

The camera is an Intel RealSense D435i mounted on the UR7e wrist.

| Topic | Purpose |
|---|---|
| `/camera/camera/color/image_raw` | RGB image |
| `/camera/camera/depth/image_rect_raw` | Original depth image |
| `/camera/camera/aligned_depth_to_color/image_raw` | Depth aligned to RGB |
| `/camera/camera/aligned_depth_to_color/camera_info` | Aligned depth intrinsics |

Depth alignment must be on (`sat_vision.launch.py start_camera:=true` does this, or run `ros2 param set /camera/camera align_depth.enable true`). The aligned stream was verified at about 28–30 Hz, `16UC1`, 640 × 480, frame `camera_color_optical_frame`.

Verified aligned intrinsics: `fx = 613.734375`, `fy = 613.934387`, `cx = 313.842224`, `cy = 243.751633`. The depth processor now reads these from `camera_info` and uses the values above only as a fallback until the first message arrives.

**Depth scale:** 0.001 m per raw unit is still a PLACEHOLDER (see section 5).

### C. 3D Polygon Estimation

Files: `depth_utils.py`, `depth_processor_node.py`

The cardboard is flat, so it is modelled as a polygon on a plane:

1. Rasterize the detector's polygon into a pixel mask.
2. Keep valid depth pixels inside it, then drop outliers far from the median depth (for example, rim pixels that see the ceiling behind the cardboard).
3. **Refine the outline with depth** (`refine_with_depth`, on by default). The color polygon can leak onto background of a similar color (black paper against a dark room). The pixels that survived step 2 can't, because background at another distance was removed. Rasterize those pixels, fill small depth holes (`refine_close_px`), keep the largest connected region, and trace its outline (`refine_epsilon_px`). That outline replaces the color polygon from here on. `polygon_source` in the output says which one was used.
4. Back-project the pixels with the pinhole model: `X = (u - cx)·Z/fx`, `Y = (v - cy)·Z/fy`.
5. Fit a plane with SVD.
6. Cast a camera ray through each polygon vertex and intersect it with the plane. Depth is least reliable on the object's edge, so vertex depths are taken from the plane, not from the depth image.
7. If the plane fit is poor (`plane_rms_m > max_plane_rms_m`) or the plane is seen edge-on, fall back to a flat polygon at the median depth (`plane_fallback: true`).

Publishes (all in `camera_color_optical_frame`, stamped with the RGB image time):

| Topic | Type | Contents |
|---|---|---|
| `/sky_vision/obstacle_3d` | `std_msgs/String` (JSON) | `stamp {sec, nanosec}`, `frame_id`, `vertices_xyz_m`, `plane_point_xyz_m`, `plane_normal`, `plane_rms_m`, `plane_fallback`, `center_xyz_m`, `min/max/size_xyz_m`, `median_depth_m`, `valid_pixels`, `polygon_px` |
| `/sky_vision/obstacle_center` | `geometry_msgs/PointStamped` | Median point |
| `/sky_vision/obstacle_points` | `sensor_msgs/PointCloud2` | Filtered points (every `points_stride`th), for RViz |
| `/sky_vision/obstacle_marker` | `visualization_msgs/Marker` | Polygon outline, for RViz |

### D. Static Mount Transforms

File: `static_tf_node.py`

Publishes `tool0 → camera_link` and `tool0 → laser_link` once, as latched static transforms. The camera rotation is built as "camera looks along tool0 +Z" plus small roll/pitch/yaw corrections, so tuning means adjusting a few degrees rather than writing a rotation matrix. It does **not** publish the optical frame: `realsense2_camera` already publishes `camera_link → camera_color_optical_frame`, and a frame may only have one parent.

### E. Obstruction Check

Files: `obstruction_geometry.py`, `obstruction_checker_node.py`

For each `/sky_vision/obstacle_3d` message:

1. **Gate:** only counts while `/pointing_controller/state` is `TRACKING`. During `SLEWING` the laser is off and the beam sweeps through everything.
2. **Step 5:** `lookup_transform(base_link, camera_color_optical_frame, image_stamp)`, then move the polygon into `base_link`. A rigid transform keeps a flat polygon exact, unlike an axis-aligned box, which would have to grow.
3. **Step 6:** `lookup_transform(base_link, laser_link, image_stamp)`. The beam is its origin and +Z column.
4. **Step 7:** intersect the beam with the polygon's plane, express the hit point in 2D plane coordinates, and run a point-in-polygon test (concave shapes are fine). A beam within `hit_margin_m` of the edge also counts.
5. **Step 8:** after `hits_to_confirm` consecutive hits (no more than `max_hit_gap_s` apart), call `/sat_tracker/obstruct_target`, then hold off for `trigger_holdoff_s`. `sat_tracker` blacklists the satellite, enforces its own cooldown, and picks a backup at least 25° away.

Both lookups use the image timestamp, so the arm pose matches what the camera saw even while the arm is moving. Lookups never block: if TF has not arrived yet, the obstacle is retried on the next tick until it is `max_obstacle_age_s` old.

Publishes `/sky_vision/obstruction` at the check rate, whether or not an obstacle is present. Its `reason` field says what happened: `no_obstacle`, `waiting_for_tf: <error>`, `obstacle_dropped: <why>`, `clear` or `hit`. It also publishes `/sky_vision/obstruction_markers` in `base_link`: the beam, drawn all the time from the latest `laser_link` pose (green = clear, red = blocked while tracking, orange = would block but not tracking), plus the polygon and hit point when an obstacle is checked.

## 4. Running

Build and source:

```bash
cd ~/final_proj/src
colcon build --packages-select sat_vision --symlink-install
source install/setup.bash
```

Run the unit tests (pure Python, no ROS needed), from the repository root:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -v
```

### Full system

```bash
# Terminal 1: robot + tracker (see the top-level README)
ros2 launch sat_tracker sat_tracker.launch.py start_ur_driver:=false dry_run_io:=true offline_only:=true

# Terminal 2: camera + vision pipeline
ros2 launch sat_vision sat_vision.launch.py start_camera:=true
```

Leave out `start_camera:=true` if the RealSense driver is already running (check that `align_depth.enable` is true).

### Vision only, without sat_tracker

`require_tracking:=false` makes the checker act on hits even with no `/pointing_controller/state`. The UR driver must still be running so `base_link → tool0` exists.

```bash
ros2 launch sat_vision sat_vision.launch.py start_camera:=true require_tracking:=false
```

Individual nodes can still be run with `ros2 run sat_vision <cloud_detector|depth_processor|obstruction_checker|static_tf> --ros-args --params-file src/sat_vision/config/vision_params.yaml`.

## 5. Tuning the Placeholders

Every value marked `PLACEHOLDER` in `config/vision_params.yaml` needs checking on the robot. Suggested order:

1. **Depth scale.** Hold the cardboard flat at a measured distance (for example 1.00 m from the camera's front glass) and compare with `median_depth_m` from `ros2 topic echo /sky_vision/obstacle_3d`. Also check that the black paper returns depth at all: matte black can absorb the D435i's infrared pattern. The depth processor warns "insufficient valid depth" when that happens.
2. **Camera roll.** In RViz (Fixed Frame `base_link`), add the RealSense point cloud (`ros2 param set /camera/camera pointcloud.enable true`, topic `/camera/camera/depth/color/points`) and the TF display. Move the arm and check that the room stays still in RViz. If the cloud is rotated about the view axis, change `camera_roll_deg` (most likely in 90° steps).
3. **Camera position and small angles.** Measure `camera_xyz_m` from the flange centre to the camera's depth module. Then fine-tune `camera_pitch_deg` / `camera_yaw_deg` until a known object (a wall corner, the table edge) lines up while the arm moves.
4. **Laser.** Measure `laser_xyz_m` (laser exit point relative to the flange centre). Turn the laser on, point it at a wall, and compare the dot with the RViz beam marker. Adjust `laser_pitch_deg` / `laser_yaw_deg` if the real beam is not straight along the flange axis.
5. **Detection behaviour.** Adjust `hit_margin_m` and `hits_to_confirm` until blocking the beam triggers quickly and holding the cardboard near (but not in) the beam does not.

Parameters can be changed in the YAML (then relaunch) or live with `ros2 param set`. The static TF node reads its values only at startup.

## 6. Debugging and Monitoring

```bash
ros2 topic echo /sky_vision/cloud          # 2D detections
ros2 topic echo /sky_vision/obstacle_3d    # 3D polygon and plane
ros2 topic echo /sky_vision/obstruction    # hit / miss decisions
ros2 topic echo /pointing_controller/state # gate for the checker
ros2 run tf2_ros tf2_echo base_link laser_link
ros2 run tf2_tools view_frames             # PDF of the TF tree
ros2 run rqt_image_view rqt_image_view     # select /sky_vision/debug_image
```

Useful RViz displays (Fixed Frame `base_link`): TF, PointCloud2 `/sky_vision/obstacle_points`, Marker `/sky_vision/obstacle_marker`, MarkerArray `/sky_vision/obstruction_markers`.

## 7. Development Status

### Done (untested on hardware)

- [x] RGB detection → aligned depth → plane fit → 3D polygon (`depth_utils.py`, unit tested).
- [x] Static TF for camera and laser mounts, with placeholder values.
- [x] TF2 transform of the polygon into `base_link` at the image timestamp.
- [x] Laser modelled as `laser_link` origin + Z axis.
- [x] Ray vs. polygon intersection with margin (`obstruction_geometry.py`, unit tested).
- [x] Gating on `TRACKING`, debounce, and the `/sat_tracker/obstruct_target` call.
- [x] RViz output: obstacle point cloud, polygon outline, beam and hit markers.
- [x] Launch file and parameter file.

### Remaining work

- [ ] First run on the lab machine: build, launch, fix anything the unit tests could not cover (the ROS nodes have only been syntax-checked).
- [ ] Tune the placeholders (section 5): depth scale, camera mount, laser mount.
- [ ] Hardware tests, in order:
  1. Arm still, `require_tracking:=false`: hold the cardboard in the beam → `/sky_vision/obstruction` reports a hit and the RViz beam turns red.
  2. Full system with `dry_run_io:=true`: block the beam while tracking → state goes `TRACKING → SLEWING → TRACKING` on a new satellite, with no second trigger during the slew.
  3. False positives: cardboard in view but away from the beam → no trigger.
- [ ] Evaluate detection accuracy, false positives, and response time.
- [ ] Optional: predictive switching (check the beam's predicted path a few seconds ahead). This needs a `base_link → enu` TF (the 59° `base_yaw_offset_deg` from `sat_tracker`) and the predicted directions published by `sat_tracker`.

## 8. Design Considerations

- No full 3D map or SLAM is needed: one flat polygon and one ray are enough for a line-of-sight check.
- Depth is needed because the laser and camera have different origins. The same 2D outline can be in or out of the beam depending on how far away the cardboard is (parallax ≈ `fx · offset / distance` pixels).
- The camera moves with the wrist, so all transforms come from TF at the image's timestamp.
- Satellite selection stays inside `sat_tracker`. The vision package only reports confirmed obstructions.
- The polygon representation assumes flat obstacles. For bent or bulky obstacles, the plane fit falls back to a flat polygon at the median depth, which is still a reasonable approximation for thin cutouts.
